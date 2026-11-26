import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt

## dice loss
class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        """
        logits: Tensor of shape [B, C, H, W] (raw model outputs)
        targets: Tensor of shape [B, H, W] (ground truth class indices)
        """
        num_classes = logits.shape[1]
        
        # Convert targets to one-hot encoding
        targets_one_hot = F.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()  # [B, C, H, W]
        probs = F.softmax(logits, dim=1)  # convert logits to probabilities

        dims = (0, 2, 3)  # dimensions for sum: batch, height, width
        intersection = torch.sum(probs * targets_one_hot, dims)
        union = torch.sum(probs + targets_one_hot, dims)
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1.0 - dice.mean()  # mean over classes

        return dice_loss

# custom loss function combining Dice and CE
class DiceCELoss(nn.Module):
    def __init__(self, dice_weight=1.0, ce_weight=1.0):
        super(DiceCELoss, self).__init__()
        self.dice = DiceLoss()
        self.ce = nn.CrossEntropyLoss()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight

    def forward(self, logits, targets):
        """
        logits: [B, C, H, W]
        targets: [B, H, W] (class indices)
        """
        loss_dice = self.dice(logits, targets)
        loss_ce = self.ce(logits, targets)
        return self.dice_weight * loss_dice + self.ce_weight * loss_ce

class ExponentialLogCE_DiceLoss(nn.Module):
    def __init__(self, num_class, alpha = 1.0, smoothness = 1.0, beta_ce = 1.0, gamma_dice = 1.0):
        """ Custom exponential and cross entropy exponential logarithmic loss

        Args:
            num_class (_type_): number of classes to segment
            alpha (float, optional): coefficient for exponential in log. Defaults to 1.0.
            smoothness (float, optional): smoothing coefficient for dice calculation. Defaults to 1.0.
            ce_weight (_type_, optional): weight tensors of cross entropy (optional). Defaults to None.
            beta_ce (float, optional): coefficient for cross entropy loss. Defaults to 1.0.
            gamma_dice (float, optional): coefficient for dice loss. Defaults to 1.0.
        """
        super(ExponentialLogCE_DiceLoss, self).__init__()
        self.num_class = num_class
        self.alpha = alpha
        self.smoothness = smoothness
        self.beta_ce = beta_ce
        self.gamma_dice = gamma_dice
        self.CEloss = nn.CrossEntropyLoss()
        
    def forward(self, preds, targets):
        """

        Args:
            preds (_type_): Predicted tensor of the model, shape of: [B, C, H, W] batches, channels, height, width
            targets (_type_): Ground truth labels, the answer y, shape of: [B, H, W] batches, height, width
        Returns:
            combined dice and cross entropy loss processed through exponential logarithmic operation
        """
        
        # cross entropy loss
        ce = self.CEloss(preds, targets)
        
        #predictions to softmax
        probabilities = F.softmax(preds, dim = 1)
        
        #One hot encode targets
        targets_onehot = F.one_hot(targets, self.num_class).permute(0, 3, 1, 2).float()
        
        #Dice loss per class
        dims = (0, 2, 3)
        intersection = torch.sum(probabilities * targets_onehot, dims)
        cardinality = torch.sum(probabilities + targets_onehot, dims)
        dice_loss_mean = (1.0 -  (2.0 * intersection + self.smoothness) / (cardinality + self.smoothness)).mean()
        
        #exponential log 
        exp_log_ce = torch.log1p_(torch.exp(-self.alpha * ce)).pow(self.beta_ce)
        exp_log_dice = torch.log1p(torch.exp(-self.alpha * dice_loss_mean)).pow(self.gamma_dice)
        #exp_log_dice_mean = exp_log_dice.mean()
        
        expDiceCEloss= exp_log_ce + exp_log_dice
        
        return expDiceCEloss

## Custom loss inspired by ensemble criteria
# based on distance between centroids, connectivity, area consistency and missing whole class penalty        
class EnsembleInspiredLoss(nn.Module):
    def __init__(self, dst_threshold=2.0, upp_dst_threshold=8.0, 
                 area_ratio_threshold=200, image_size=256):
        super(EnsembleInspiredLoss, self).__init__()
        
        self.dst_threshold = dst_threshold
        self.upp_dst_threshold = upp_dst_threshold
        self.area_ratio_threshold = area_ratio_threshold
        self.image_size = image_size
        
        # Loss component weights
        self.distance_weight = 0.5
        self.connectivity_weight = 0.5
        #self.area_consistency_weight = 0.5
        self.base_ce_weight =  1.0
        
        # Base loss
        self.ce_loss = nn.CrossEntropyLoss()
        
        # We'll create coordinate grids dynamically to ensure correct device
        
    def compute_centroid(self, mask):
        """
        Compute centroid of a soft mask (differentiable version of mean position)
        mask: [B, H, W] soft mask values between 0 and 1
        """
        device = mask.device
        B, H, W = mask.shape
        
        # Create coordinate grids on the same device as mask
        y_coords = torch.arange(H, device=device, dtype=mask.dtype).view(1, H, 1)
        x_coords = torch.arange(W, device=device, dtype=mask.dtype).view(1, 1, W)
        
        # Weighted average of coordinates
        total_mass = mask.sum(dim=(1, 2), keepdim=True) + 1e-8  # [B, 1, 1]
        
        # Compute weighted centroids
        y_centroid = (mask * y_coords).sum(dim=(1, 2), keepdim=True) / total_mass  # [B, 1, 1]
        x_centroid = (mask * x_coords).sum(dim=(1, 2), keepdim=True) / total_mass  # [B, 1, 1]
        
        return y_centroid.squeeze(), x_centroid.squeeze()  # [B], [B]
    
    def euclidean_distance_loss(self, pred_soft, target_onehot):
        """
        Penalize when predicted and ground truth centroids are far apart
        Similar to your euclidean_dst function but differentiable
        """
        num_classes = pred_soft.shape[1]
        distance_losses = []
        device = pred_soft.device
        
        for c in range(num_classes):
            pred_mask = pred_soft[:, c]  # [B, H, W]
            target_mask = target_onehot[:, c]  # [B, H, W]
            
            # Skip if no target pixels for this class
            class_present = target_mask.sum(dim=(1, 2)) > 0  # [B]
            
            if class_present.sum() > 0:
                # Compute centroids
                pred_y, pred_x = self.compute_centroid(pred_mask)
                target_y, target_x = self.compute_centroid(target_mask)
                
                # Euclidean distance
                distance = torch.sqrt((pred_x - target_x)**2 + (pred_y - target_y)**2 + 1e-8)
                
                # Penalty based on your thresholds
                penalty = torch.where(
                    distance < self.dst_threshold,
                    torch.zeros_like(distance),  # Good case - no penalty
                    torch.where(
                        distance < self.upp_dst_threshold,
                        distance / self.upp_dst_threshold,  # Moderate penalty
                        torch.ones_like(distance) * 2.0  # High penalty for far distances
                    )
                )
                
                # Only apply to batches where class is present
                penalty = penalty * class_present.float()
                distance_losses.append(penalty.mean())
        
        if distance_losses:
            return torch.stack(distance_losses).mean()
        else:
            return torch.tensor(0.0, device=device, dtype=pred_soft.dtype)
    
    def connectivity_loss(self, pred_soft):
        """
        Encourage connectivity by penalizing fragmented predictions
        Soft approximation of your connected() function
        """
        connectivity_losses = []
        device = pred_soft.device
        
        for c in range(pred_soft.shape[1]):
            class_pred = pred_soft[:, c]  # [B, H, W]
            
            # Compute "connectivity" using local coherence
            # Penalize when neighboring pixels have very different predictions
            
            # Horizontal differences
            h_diff = torch.abs(class_pred[:, :, 1:] - class_pred[:, :, :-1])
            # Vertical differences  
            v_diff = torch.abs(class_pred[:, 1:, :] - class_pred[:, :-1, :])
            
            # Average local variation (higher = more fragmented)
            h_variation = h_diff.mean(dim=(1, 2))  # [B]
            v_variation = v_diff.mean(dim=(1, 2))  # [B]
            
            connectivity_penalty = (h_variation + v_variation) / 2
            connectivity_losses.append(connectivity_penalty.mean())
        
        if connectivity_losses:
            return torch.stack(connectivity_losses).mean()
        else:
            return torch.tensor(0.0, device=device, dtype=pred_soft.dtype)
    
    def area_consistency_loss(self, pred_soft, target_onehot):
        """
        Penalize large differences in predicted vs target area
        Similar to your SA_u vs SA_m comparison
        """
        area_losses = []
        device = pred_soft.device
        
        for c in range(pred_soft.shape[1]):
            pred_area = pred_soft[:, c].sum(dim=(1, 2))  # [B]
            target_area = target_onehot[:, c].sum(dim=(1, 2))  # [B]
            
            # Skip if no target area
            class_present = target_area > 0
            
            if class_present.sum() > 0:
                # Relative area difference
                area_ratio = pred_area / (target_area + 1e-8)
                
                # Penalty for ratios far from 1.0
                area_penalty = torch.abs(torch.log(area_ratio + 1e-8))
                
                # Apply threshold similar to your area_ratio_threshold
                normalized_penalty = torch.clamp(area_penalty / 2.0, 0, 1)  # Normalize
                
                # Only apply to batches where class is present
                penalty = normalized_penalty * class_present.float()
                area_losses.append(penalty.mean())
        
        if area_losses:
            return torch.stack(area_losses).mean()
        else:
            return torch.tensor(0.0, device=device, dtype=pred_soft.dtype)
    
    def missing_class_penalty(self, pred_soft, target_onehot):
        """
        Heavy penalty when model completely misses a class that should be present
        Similar to your logic gate 1 and 2 cases
        """
        missing_penalties = []
        device = pred_soft.device
        
        for c in range(pred_soft.shape[1]):
            pred_area = pred_soft[:, c].sum(dim=(1, 2))  # [B]
            target_area = target_onehot[:, c].sum(dim=(1, 2))  # [B]
            
            # Class should be present but prediction is almost zero
            should_exist = target_area > 10  # Threshold for "class exists"
            barely_predicted = pred_area < 1.0  # Almost no prediction
            
            missing_mask = should_exist & barely_predicted
            penalty = missing_mask.float() * 5.0  # Heavy penalty
            
            missing_penalties.append(penalty.mean())
        
        if missing_penalties:
            return torch.stack(missing_penalties).mean()
        else:
            return torch.tensor(0.0, device=device, dtype=pred_soft.dtype)
    
    def forward(self, pred, target):
        """
        pred: [B, C, H, W] - model predictions (logits)
        target: [B, H, W] - ground truth class indices
        """
        # Convert to soft predictions and one-hot targets
        pred_soft = torch.softmax(pred, dim=1)
        target_onehot = F.one_hot(target.long(), pred.shape[1]).float()
        target_onehot = target_onehot.permute(0, 3, 1, 2)  # [B, C, H, W]
        
        # Base classification loss
        ce_loss = self.ce_loss(pred, target)
        
        # Custom loss components based on your ensemble logic
        distance_loss = self.euclidean_distance_loss(pred_soft, target_onehot)
        connectivity_loss = self.connectivity_loss(pred_soft)
        #area_loss = self.area_consistency_loss(pred_soft, target_onehot)
        #missing_loss = self.missing_class_penalty(pred_soft, target_onehot)
        
        # Combine all components
        total_loss = (
            #self.base_ce_weight * ce_loss +
            distance_loss + connectivity_loss #+
            #self.area_consistency_weight * area_loss +
            #2.0 * missing_loss  # Heavy weight for missing classes
        )
        
        # Store components for monitoring
        self.loss_components = {
            'ce': ce_loss.item(),
            'distance': distance_loss.item(),
            'connectivity': connectivity_loss.item(),
            #'area': area_loss.item(),
            #'missing': missing_loss.item(),
            'total': total_loss.item()
        }
        
        return total_loss
    
    def get_loss_breakdown(self):
        """Get detailed breakdown of loss components"""
        if hasattr(self, 'loss_components'):
            return self.loss_components
        return {}
    
## Custom loss for class confusion with penalty matrix
class ConfusionPenaltyLoss(nn.Module):
    def __init__(self, num_classes=11, penalty_matrix=None, reduction="mean"):
        super().__init__()
        self.num_classes = num_classes
        self.reduction = reduction
        
        if penalty_matrix is None:
            penalty_matrix = torch.randn(num_classes, num_classes)
        
        penalty_matrix.fill_diagonal_(1.0) # Correct predictions have a weight of 1
        self.register_buffer("penalty_matrix", penalty_matrix)

    def forward(self, logits, targets):
        """
        logits: [B, C, H, W] (raw outputs from network)
        targets: [B, H, W] (ground truth labels, long dtype)
        """
        B, C, H, W = logits.shape
        logits_flat = logits.permute(0, 2, 3, 1).reshape(-1, C)   # [N, C]
        targets_flat = targets.view(-1)                           # [N]
        
        ce_loss = F.cross_entropy(logits_flat, targets_flat, reduction="none")  # [N]

        with torch.no_grad():
            pred_flat = logits_flat.argmax(dim=1)  # [N]


        
        penalties = self.penalty_matrix.to(targets_flat.device)[targets_flat, pred_flat]  # [N]


        loss = penalties * ce_loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss.view(B, H, W)
        

class FocalLoss(nn.Module):
    """
    Focal Loss for multi-class segmentation.
    It addresses class imbalance by down-weighting easy examples, 
    focusing the training on hard-to-classify pixels.
    """
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        """
        Args:
            alpha (torch.Tensor, optional): A manual rescaling weight given to each class.
                                            If given, has to be a Tensor of size C.
                                            Defaults to None.
            gamma (float, optional): The focusing parameter. Higher values give more 
                                     focus to hard examples. Defaults to 2.0.
            reduction (str, optional): 'mean', 'sum', or 'none'. Defaults to 'mean'.
        """
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        Args:
            inputs (torch.Tensor): Model output of shape [B, C, H, W].
            targets (torch.Tensor): Ground truth of shape [B, H, W].
        
        Returns:
            torch.Tensor: The calculated focal loss.
        """
        # Calculate the cross-entropy loss without reduction
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        
        # Calculate the probability of the correct class
        pt = torch.exp(-ce_loss)
        
        # Calculate the focal loss
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def get_boundary_mask(mask, kernel_size=3):
    """
    Creates a boundary mask from a segmentation mask.
    Args:
        mask (torch.Tensor): The segmentation mask of shape [B, H, W].
        kernel_size (int): The size of the kernel for dilation.
    Returns:
        torch.Tensor: The boundary mask of shape [B, 1, H, W].
    """
    # Unsqueeze to add a channel dimension for conv operations
    mask_one_hot = F.one_hot(mask, num_classes=mask.max() + 1).permute(0, 3, 1, 2).float()
    
    # Use max pooling as a simple and effective dilation operation
    dilated = F.max_pool2d(mask_one_hot, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
    eroded = 1 - F.max_pool2d(1 - mask_one_hot, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)

    boundary = (dilated - eroded).sum(dim=1, keepdim=True)
    boundary = (boundary > 0).float()
    return boundary

class BoundaryDiceLoss(nn.Module):
    """
    Dice Loss that focuses only on the boundary regions of the segmentation mask.
    """
    def __init__(self, smooth=1e-6):
        super(BoundaryDiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, inputs, targets):
        """
        Args:
            inputs (torch.Tensor): Model output logits [B, C, H, W].
            targets (torch.Tensor): Ground truth labels [B, H, W].
        """
        # Get softmax probabilities
        probs = F.softmax(inputs, dim=1)
        
        # Get one-hot encoded target
        targets_one_hot = F.one_hot(targets, num_classes=inputs.shape[1]).permute(0, 3, 1, 2).float()
        
        # Get the boundary mask from the ground truth
        boundary_mask = get_boundary_mask(targets)
        
        # Filter probabilities and targets to only include boundaries
        probs_boundary = probs * boundary_mask
        targets_boundary = targets_one_hot * boundary_mask
        
        # Flatten
        probs_boundary = probs_boundary.reshape(probs_boundary.shape[0], -1)
        targets_boundary = targets_boundary.reshape(targets_boundary.shape[0], -1)
        
        # Calculate intersection and union over the boundary
        intersection = (probs_boundary * targets_boundary).sum()
        dice_score = (2. * intersection + self.smooth) / (probs_boundary.sum() + targets_boundary.sum() + self.smooth)
        
        return 1. - dice_score

# Note: A BoundaryIoULoss would be implemented identically, just with the IoU formula:
# iou_score = (intersection + self.smooth) / (probs_boundary.sum() + targets_boundary.sum() - intersection + self.smooth)


class BoundaryIOU(nn.Module):
    """
    Dice Loss that focuses only on the boundary regions of the segmentation mask.
    """
    def __init__(self, smooth=1e-6):
        super(BoundaryIOU, self).__init__()
        self.smooth = smooth

    def forward(self, inputs, targets):
        """
        Args:
            inputs (torch.Tensor): Model output logits [B, C, H, W].
            targets (torch.Tensor): Ground truth labels [B, H, W].
        """
        # Get softmax probabilities
        probs = F.softmax(inputs, dim=1)
        
        # Get one-hot encoded target
        targets_one_hot = F.one_hot(targets, num_classes=inputs.shape[1]).permute(0, 3, 1, 2).float()
        
        # Get the boundary mask from the ground truth
        boundary_mask = get_boundary_mask(targets)
        
        # Filter probabilities and targets to only include boundaries
        probs_boundary = probs * boundary_mask
        targets_boundary = targets_one_hot * boundary_mask
        
        # Flatten
        probs_boundary = probs_boundary.reshape(probs_boundary.shape[0], -1)
        targets_boundary = targets_boundary.reshape(targets_boundary.shape[0], -1)
        
        # Calculate intersection and union over the boundary
        intersection = (probs_boundary * targets_boundary).sum()
        iou_score = (intersection + self.smooth) / (probs_boundary.sum() + targets_boundary.sum() - intersection + self.smooth)
        
        return 1. - iou_score

class CombinedLoss(nn.Module):
    """
    Combines Focal Loss and Boundary Dice Loss with learnable weights.
    The individual loss functions are created internally.
    """
    def __init__(self, focal_gamma=2.0, b_dice_smooth=1e-6):
        """
        Args:
            focal_gamma (float): The gamma parameter for the internal Focal Loss.
            b_dice_smooth (float): The smooth parameter for the internal Boundary Dice Loss.
        """
        super(CombinedLoss, self).__init__()
        # Instantiate internal loss functions
        self.boundary_iou_loss = BoundaryIOU(smooth = b_dice_smooth)
        self.boundary_dice_loss = BoundaryDiceLoss(smooth=b_dice_smooth)
        self.focal_loss = FocalLoss(gamma=focal_gamma)
        self.confusion_penalty_loss = ConfusionPenaltyLoss()
        self.ensemble_inspired_loss = EnsembleInspiredLoss()
        self.dice_loss = DiceLoss()
        self.ce = nn.CrossEntropyLoss()        
        
        # Learnable parameters (log variances for numerical stability)
        self.log_vars = nn.Parameter(torch.zeros(6))
        #self.log_vars = nn.Parameter(torch.randn(7))
    def forward(self, inputs, targets, return_weights = False):
        """
        Args:
            inputs (torch.Tensor): Model output logits [B, C, H, W].
            targets (torch.Tensor): Ground truth labels [B, H, W].
        
        Returns:
            torch.Tensor: The final combined, weighted loss.
        """
        # --- Calculate Loss Term 1: Boundary IOU Loss ---
        loss1 = self.boundary_iou_loss(inputs, targets)
        precision1 = 0.5 * torch.exp(-self.log_vars[0])
        term1 = precision1 * loss1 + 0.5 * self.log_vars[0]
        
        
        # --- Calculate Loss Term 2: Boundary Dice Loss ---
        loss2 = self.boundary_dice_loss(inputs, targets)
        precision2 = 0.5 * torch.exp(-self.log_vars[1])
        term2 = precision2 * loss2 + 0.5 * self.log_vars[1]
        
        
        # --- Calculate Loss Term 3: Focal Loss ---
        loss3 = self.focal_loss(inputs, targets)
        precision3 = 0.5 * torch.exp(-self.log_vars[2])
        term3 = precision3 * loss3 + 0.5 * self.log_vars[2]
        
        # # --- Calculate Loss Term 4: Confusion Penalty Loss ---
        # loss4 = self.confusion_penalty_loss(inputs, targets)
        # precision4 = 0.5 * torch.exp(-self.log_vars[3])
        # term4 = precision4 * loss4 + 0.5 * self.log_vars[3]
        
        # --- Calculate Loss Term 5: Ensemble inspired custom Loss ---
        loss5 = self.ensemble_inspired_loss(inputs, targets)
        precision5 = 0.5 * torch.exp(-self.log_vars[3])
        term5 = precision5 * loss5 + 0.5 * self.log_vars[3]
        
        # --- Calculate Loss Term 6: Dice Loss ---
        loss6 = self.dice_loss(inputs, targets)
        precision6 = 0.5 * torch.exp(-self.log_vars[4])
        term6 = precision6 * loss6 + 0.5 * self.log_vars[4]
        
        # --- Calculate Loss Term 7: Cross entropy Loss ---
        loss7 = self.ce(inputs, targets)
        precision7 = 0.5 * torch.exp(-self.log_vars[5])
        term7 = precision7 * loss7 + 0.5 * self.log_vars[5]
        total_loss = term1 + term2 + term3 + term5 + term6 + term7
        
        if return_weights:
            precisions = torch.stack([precision1, precision2, precision3, precision5, precision6, precision7])
            return total_loss, precisions
        else:
            return total_loss


class CombinedLossV2(nn.Module):
    """
    Combines seven loss functions with learnable weights derived from a softmax.
    The weights are guaranteed to be positive and sum to 1.
    """
    def __init__(self, focal_gamma=2.0, b_dice_smooth=1e-6):
        """
        Args:
            focal_gamma (float): The gamma parameter for the internal Focal Loss.
            b_dice_smooth (float): The smooth parameter for the internal Boundary Dice Loss.
        """
        
        
        super(CombinedLossV2, self).__init__()
        
        # --- 1. Instantiate internal loss functions ---
        self.boundary_iou_loss = BoundaryIOU(smooth = b_dice_smooth)
        self.boundary_dice_loss = BoundaryDiceLoss(smooth=b_dice_smooth)
        self.focal_loss = FocalLoss(gamma=focal_gamma)
        self.confusion_penalty_loss = ConfusionPenaltyLoss()
        self.ensemble_inspired_loss = EnsembleInspiredLoss()
        self.dice_loss = DiceLoss()
        self.ce = nn.CrossEntropyLoss()        
        self.loss_logits = nn.Parameter(torch.zeros(6))
        # --- 2. Learnable parameters ---
        # Define 7 learnable logits, one for each loss.
        # Initializing to zeros means all losses start with equal weight (1/7).
        

    def forward(self, inputs, targets, return_weights = False):
        """
        Args:
            inputs (torch.Tensor): Model output logits [B, C, H, W].
            targets (torch.Tensor): Ground truth labels [B, H, W].
        
        Returns:
            torch.Tensor: The final combined, weighted loss.
        """
        
        # --- 1. Calculate all individual losses ---
        loss1 = self.boundary_iou_loss(inputs, targets)
        loss2 = self.boundary_dice_loss(inputs, targets)
        loss3 = self.focal_loss(inputs, targets)
        #loss4 = self.confusion_penalty_loss(inputs, targets)
        loss5 = self.ensemble_inspired_loss(inputs, targets)
        loss6 = self.dice_loss(inputs, targets)
        loss7 = self.ce(inputs, targets)
        
        # --- 2. Calculate weights ---
        # Apply softmax to the logits to get weights that sum to 1
        #print("logits", self.loss_logits.device)
        weights = F.softmax(self.loss_logits, dim=0)
        
        
        #print("weights:", weights.device)
        
        # --- 3. Combine losses ---
        # Stack all losses into a single tensor
        all_losses = torch.stack([loss1, loss2, loss3, 
                                  loss5, loss6, loss7])
        
        
        #print("loss:", all_losses.device)
        
        
        # Apply weights
        # total_loss = w[0]*L1 + w[1]*L2 + ...
        total_loss = torch.sum(weights * all_losses)
        
        if return_weights:
            return total_loss, weights
        return total_loss
    
    
    
    
class HausdorffLoss(nn.Module):
    """
    Differentiable Hausdorff Loss for multi-class segmentation.
    Accepts raw logits and integer targets, applies softmax internally.
    """

    def __init__(self, classes=None, reduction='mean', device='cuda'):
        super().__init__()
        self.classes = classes
        self.reduction = reduction
        self.device = device

    def forward(self, logits, target):
        """
        Args:
            logits: [B, C, H, W] raw network outputs
            target: [B, H, W] integer labels
        Returns:
            scalar loss
        """
        B, C, H, W = logits.shape
        if self.classes is None:
            classes = range(C)
        else:
            classes = self.classes

        # Apply softmax internally
        pred = F.softmax(logits, dim=1)  # [B, C, H, W]

        total_loss = 0.0

        for c in classes:
            # Binary mask for current class
            target_c = (target == c).float()  # [B,H,W]
            pred_c   = pred[:, c, :, :]       # [B,H,W]

            batch_loss = 0.0
            for b in range(B):
                t = target_c[b].detach().cpu().numpy()
                if t.sum() == 0:
                    continue
                dt_target = torch.from_numpy(distance_transform_edt(t == 0)).float().to(self.device)
                dt_pred   = torch.from_numpy(distance_transform_edt(t == 1)).float().to(self.device)

                term = torch.mean(pred_c[b] * dt_target + target_c[b] * dt_pred)
                batch_loss += term

            if self.reduction == 'mean':
                batch_loss /= B
            total_loss += batch_loss

        if self.reduction == 'mean':
            total_loss /= len(classes)

        return total_loss
    
class JointCELossHausdorff(nn.Module):
    """
    Combined CrossEntropy + Hausdorff Loss.
    """

    def __init__(self, lambda_hd=0.1, classes=None, device='cuda'):
        """
        Args:
            lambda_hd: weight for the Hausdorff loss
            classes: list of class indices to include
        """
        super().__init__()
        self.ce = nn.CrossEntropyLoss()  # standard CE
        self.hd = HausdorffLoss(classes=classes, device=device)
        self.lambda_hd = lambda_hd

    def forward(self, logits, target):
        ce_loss = self.ce(logits, target)
        hd_loss = self.hd(logits, target)
        total_loss = ce_loss + self.lambda_hd * hd_loss
        return total_loss
    
class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.3, beta=0.7, smooth=1e-6):
        """
        alpha: FP penalty (lower = less penalty on false positives)
        beta:  FN penalty (higher = more penalty on false negatives)
        alpha + beta should = 1.0
        """
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
    
    def forward(self, pred, target):
        # pred:   raw logits [B, C, H, W]
        # target: class indices [B, H, W]
        
        # Softmax to get probabilities
        pred = torch.softmax(pred, dim=1)
        
        # One hot encode target [B, H, W] → [B, C, H, W]
        target_one_hot = F.one_hot(
            target.long(), 
            num_classes=pred.shape[1]
        ).permute(0, 3, 1, 2).float()
        
        # Flatten spatial dimensions for calculation
        pred_flat = pred.contiguous().view(-1)
        target_flat = target_one_hot.contiguous().view(-1)
        
        TP = (pred_flat * target_flat).sum()
        FP = (pred_flat * (1 - target_flat)).sum()
        FN = ((1 - pred_flat) * target_flat).sum()
        
        tversky = (TP + self.smooth) / (
            TP + self.alpha * FP + self.beta * FN + self.smooth
        )
        
        return 1 - tversky


class TverskyCELoss(nn.Module):
    def __init__(self, ce_weight=0.5, tversky_weight=0.5, 
                 alpha=0.3, beta=0.7):
        """
        ce_weight:      weight for CrossEntropy loss
        tversky_weight: weight for Tversky loss
        alpha:          FP penalty in Tversky
        beta:           FN penalty in Tversky
        """
        super().__init__()
        self.ce_weight = ce_weight
        self.tversky_weight = tversky_weight
        self.ce = nn.CrossEntropyLoss()
        self.tversky = TverskyLoss(alpha=alpha, beta=beta)
    
    def forward(self, pred, target):
        ce_loss      = self.ce(pred, target.long())
        tversky_loss = self.tversky(pred, target.long())
        
        combined = (self.ce_weight * ce_loss + 
                    self.tversky_weight * tversky_loss)
        
        return combined
    


# class SpatialConsistencyLoss(nn.Module):
#     def __init__(self, lambda_weight=0.1, num_classes=11):
#         super().__init__()
#         self.lambda_weight = lambda_weight
#         self.num_classes = num_classes
    
#     def forward(self, pred, target):
#         prob = torch.softmax(pred, dim=1)  # [B, C, H, W]
        
#         loss = torch.tensor(0.0, device=pred.device)
        
#         neighbors = [
#             (prob[:, :, :, :-1], prob[:, :, :, 1:]),   # horizontal
#             (prob[:, :, :-1, :], prob[:, :, 1:, :]),   # vertical
#         ]
        
#         for p_center, p_neighbor in neighbors:
#             for c1 in range(1, self.num_classes):       # skip BG
#                 for c2 in range(1, self.num_classes):   # skip BG
#                     if c1 == c2:
#                         continue
#                     if abs(c1 - c2) <= 2:               # allow adjacent vertebrae
#                         continue
#                     penalty = p_center[:, c1, :, :] * p_neighbor[:, c2, :, :]
#                     loss += penalty.mean()
        
#         return self.lambda_weight * loss


# class Stage2Loss(nn.Module):
#     def __init__(self, lambda_weight=0.1):
#         super().__init__()
#         self.ce = nn.CrossEntropyLoss()
#         self.sp = SpatialConsistencyLoss(lambda_weight=lambda_weight)
    
#     def forward(self, pred, target):
#         ce_loss = self.ce(pred, target.long())
#         sp_loss = self.sp(pred, target)
#         return ce_loss + sp_loss
    
    
import torch
import torch.nn as nn
import torch.nn.functional as F

class SpatialConsistencyLoss(nn.Module):
    """
    Penalizes anatomically inconsistent adjacent pixel predictions.

    strict=False (gap-tolerant): non-background classes can touch
        if they are anatomically adjacent (|c1-c2| <= gap).
    strict=True (BG-buffer): any two different non-background classes
        touching is penalized — use with buffered labels.
    """
    def __init__(self, lambda_weight=0.1, num_classes=11, bg_class=0,
                 strict=False, gap=2):
        super().__init__()
        self.lambda_weight = lambda_weight
        self.num_classes = num_classes
        self.bg_class = bg_class
        self.strict = strict
        self.gap = gap

    def forward(self, pred, target=None):
        # pred: raw logits [B, C, H, W]
        prob = torch.softmax(pred, dim=1)

        loss = torch.tensor(0.0, device=pred.device)

        # 2 directions cover all 4 neighbors (left=right shifted, top=bottom shifted)
        neighbor_pairs = [
            (prob[:, :, :, :-1], prob[:, :, :, 1:]),   # horizontal
            (prob[:, :, :-1, :], prob[:, :, 1:, :]),   # vertical
        ]

        for p_center, p_neighbor in neighbor_pairs:
            for c1 in range(self.num_classes):
                for c2 in range(self.num_classes):

                    if c1 == c2:
                        continue  # same class touching itself — always valid

                    if self.strict:
                        # BG-buffer version: BG involved anywhere — skip
                        if c1 == self.bg_class or c2 == self.bg_class:
                            continue
                        # any two different non-BG classes — penalize
                    else:
                        # gap-tolerant version: skip BG and skip adjacent classes
                        if c1 == self.bg_class or c2 == self.bg_class:
                            continue
                        if abs(c1 - c2) <= self.gap:
                            continue

                    penalty = p_center[:, c1, :, :] * p_neighbor[:, c2, :, :]
                    loss += penalty.mean()

        return self.lambda_weight * loss

class SpatialConsistencyLossV2(nn.Module):
    def __init__(self, num_classes=11, bg_class=0, strict=False, gap=2):
        super().__init__()
        c = torch.arange(num_classes)
        d = (c[:, None] - c[None, :]).abs()
        M = (d > (0 if strict else gap)).float()          # penalized pairs
        M[bg_class, :] = 0; M[:, bg_class] = 0
        self.register_buffer("M", M)

    def forward(self, pred, target=None):
        p = torch.softmax(pred, dim=1)
        total = 0.0
        for a, b in ((p[..., :-1], p[..., 1:]), (p[..., :-1, :], p[..., 1:, :])):
            total = total + (a * torch.einsum("cd,bdhw->bchw", self.M, b)).sum(1).mean()
        return total        # raw, no lambda

class Stage2Loss(nn.Module):
    def __init__(self, lambda_weight=0.0, crf_weight=1.0, num_classes=11,
                 strict=False, gap=2, focal_gamma=2.0, crf_row_stride=1):
        super().__init__()
        self.focal = FocalLoss(gamma=focal_gamma)
        self.sp  = SpatialConsistencyLoss(lambda_weight=lambda_weight, num_classes=num_classes,
                                          strict=strict, gap=gap) if lambda_weight > 0 else None
        self.crf = ColumnOrderCRFLoss(row_stride=crf_row_stride) if crf_weight > 0 else None
        self.crf_w = crf_weight
        self.step, self.last = 0, {}

    def forward(self, pred, target):
        t = target.long()
        total = f = self.focal(pred, t)
        self.last = {"focal": f.item()}
        if self.sp is not None:
            sp = self.sp(pred, t); total = total + sp
            self.last["spatial_w"] = sp.item()
        if self.crf is not None:
            c = self.crf(pred, t); total = total + self.crf_w * c
            self.last["crf_raw"] = c.item()
        self.step += 1
        if self.step % 50 == 0:
            print("  " + " | ".join(f"{k} {v:.4f}" for k, v in self.last.items()))
        return total
    
import torch, torch.nn as nn

BODY_IDS = [2, 4, 6, 8, 10]   # C2..C6, group 1
ARCH_IDS = [1, 3, 5, 7, 9]    # C2..C6, group 2

class ColumnOrderCRFLoss(nn.Module):
    """log Z - score(GT) per image column and group, averaged per pixel.
    Z sums over all non-decreasing level sequences (same table as the decoder, max -> logsumexp)."""
    def __init__(self, ids_by_group=None, num_classes=11, row_stride=1):
        super().__init__()
        self.ids = ids_by_group or {1: BODY_IDS, 2: ARCH_IDS}
        self.row_stride = row_stride
        group = torch.zeros(num_classes, dtype=torch.long)
        level = torch.zeros(num_classes, dtype=torch.long)
        for g, ids in self.ids.items():
            for l, c in enumerate(ids):
                group[c] = g; level[c] = l
        self.register_buffer("group", group)
        self.register_buffer("level", level)

    def forward(self, logits, target):                 # logits [B,11,H,W], target [B,H,W]
        logits, target = logits.float(), target.long()
        if self.row_stride > 1:                        # a subsequence of a monotone sequence is still monotone
            logits = logits[:, :, ::self.row_stride, :]
            target = target[:, ::self.row_stride, :]
        B, C, H, W = logits.shape
        group = self.group.to(target.device)
        level = self.level.to(target.device)
        gt_group, gt_level = group[target], level[target]
        total, npix = logits.new_zeros(()), 0
        for g, ids in self.ids.items():
            s = logits[:, ids]                         # [B,5,H,W]
            L = s.shape[1]
            m = gt_group == g                          # pixels of this group in the ground truth
            if not m.any():
                continue
            alpha = logits.new_full((B, L, W), -1e4)
            alpha[:, 0] = 0.0                          # virtual start: any first level allowed
            for y in range(H):
                new = s[:, :, y, :] + torch.logcumsumexp(alpha, dim=1)   # previous level <= current
                alpha = torch.where(m[:, y, :].unsqueeze(1), new, alpha) # rows outside the group are skipped
            logZ = torch.logsumexp(alpha, dim=1)       # [B,W]
            gt_score = (s.gather(1, gt_level.unsqueeze(1)).squeeze(1) * m).sum(1)   # [B,W]
            has = m.any(1)                             # columns that contain this group
            total = total + (logZ - gt_score)[has].sum()
            npix += int(m.sum())
        return total / max(npix, 1)