import torch
import torch.nn as nn
import torch.nn.functional as F
# from pytorch_zoo.loss import lovasz_hinge
from torch.nn.modules.loss import CrossEntropyLoss




__all__ = ['GT_BceDiceLoss','GT_BceDiceLoss_new','GT_BceDiceLoss_new1','GT_BceDiceLoss_FocalBoundary']



##############medt##################
import torch
from torch.nn.functional import cross_entropy
from torch.nn.modules.loss import _WeightedLoss


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, input, target):
        input = torch.sigmoid(input)
        bce = F.binary_cross_entropy(input, target, reduction='none')
        pt = torch.exp(-bce)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce
        return focal_loss.mean()


class BoundaryLoss(nn.Module):
    def __init__(self):
        super().__init__()
        laplacian = torch.tensor([[0,-1,0],[-1,4,-1],[0,-1,0]], dtype=torch.float32)
        self.laplacian = nn.Parameter(laplacian.view(1,1,3,3), requires_grad=False)
    
    def forward(self, pred, target):
        pred = torch.sigmoid(pred)
        target_boundary = F.conv2d(target, self.laplacian, padding=1)
        pred_boundary = F.conv2d(pred, self.laplacian, padding=1)
        return F.mse_loss(pred_boundary, target_boundary)


class BCEDiceLoss_newversion(nn.Module):
    def __init__(self):
        super().__init__()
        self.bceloss = nn.BCELoss()

    def forward(self, input, target):
        
        input = torch.sigmoid(input)
        
        
        smooth = 1e-5
        
        num = target.size(0)

      
        input = input.view(num, -1)
        target = target.view(num, -1)
        bce = self.bceloss(input,target)
        intersection = (input * target)
        dice = (2. * intersection.sum(1).pow(2) + smooth) / (input.sum(1).pow(2) + target.sum(1).pow(2) + smooth)
        
      
        
        dice_loss = 1 - dice.sum() / num
  


        return bce +dice_loss
         
    
 
   
class GT_BceDiceLoss(nn.Module):
    def __init__(self):
        super(GT_BceDiceLoss, self).__init__()
        self.bcedice = BCEDiceLoss()

    def forward(self, pre,out, target):
        bcediceloss = self.bcedice(out, target)
        #print(len(out[0]))
        gt_pre4, gt_pre3, gt_pre2, gt_pre1,gt_pre0 = pre
        gt_loss =  self.bcedice(gt_pre4, target) * 0.1 + self.bcedice(gt_pre3, target) * 0.2 + self.bcedice(gt_pre2, target) * 0.3 + self.bcedice(gt_pre1, target) * 0.4 +self.bcedice(gt_pre0, target) * 0.5
        return bcediceloss + gt_loss
    
class GT_BceDiceLoss_new(nn.Module):
    def __init__(self):
        super(GT_BceDiceLoss_new, self).__init__()
        self.bcedice = BCEDiceLoss_newversion()

    def forward(self, pre,out, target):
        bcediceloss = self.bcedice(out, target)
        #print(len(out[0]))
        gt_pre4, gt_pre3, gt_pre2, gt_pre1,gt_pre0 = pre
        
        gt_loss =  self.bcedice(gt_pre4, target) * 0.1 + self.bcedice(gt_pre3, target) * 0.2 + self.bcedice(gt_pre2, target) * 0.3 + self.bcedice(gt_pre1, target) * 0.4 +self.bcedice(gt_pre0, target) * 0.5
        return bcediceloss + gt_loss


class GT_BceDiceLoss_new1(nn.Module):
    def __init__(self):
        super(GT_BceDiceLoss_new1, self).__init__()
        self.bcedice = BCEDiceLoss_newversion()

    def forward(self, pre,out, target):
        bcediceloss = self.bcedice(out, target)
        gt_pre4, gt_pre3, gt_pre2, gt_pre1,gt_pre0 = pre
        gt_loss =  self.bcedice(gt_pre4, target) * 0.1 + self.bcedice(gt_pre3, target) * 0.2 + self.bcedice(gt_pre2, target) * 0.3 + self.bcedice(gt_pre1, target) * 0.4 +self.bcedice(gt_pre0, target) * 0.5
        
        return bcediceloss + gt_loss,self.bcedice(gt_pre4, target),self.bcedice(gt_pre3, target),self.bcedice(gt_pre2, target),self.bcedice(gt_pre1, target),self.bcedice(gt_pre0, target)


class GT_BceDiceLoss_FocalBoundary(nn.Module):
    def __init__(self, focal_weight=0.5, boundary_weight=0.3):
        super(GT_BceDiceLoss_FocalBoundary, self).__init__()
        self.bcedice = BCEDiceLoss_newversion()
        self.focal = FocalLoss(alpha=0.25, gamma=2)
        self.boundary = BoundaryLoss()
        self.focal_weight = focal_weight
        self.boundary_weight = boundary_weight

    def forward(self, pre, out, target):
        bcediceloss = self.bcedice(out, target)
        focal_loss = self.focal(out, target)
        boundary_loss = self.boundary(out, target)
        
        gt_pre4, gt_pre3, gt_pre2, gt_pre1, gt_pre0 = pre
        gt_loss = (self.bcedice(gt_pre4, target) * 0.1 + 
                   self.bcedice(gt_pre3, target) * 0.2 + 
                   self.bcedice(gt_pre2, target) * 0.3 + 
                   self.bcedice(gt_pre1, target) * 0.4 + 
                   self.bcedice(gt_pre0, target) * 0.5)
        
        total_loss = (bcediceloss + gt_loss + 
                     self.focal_weight * focal_loss + 
                     self.boundary_weight * boundary_loss)
        
        return (total_loss, 
                self.bcedice(gt_pre4, target), 
                self.bcedice(gt_pre3, target), 
                self.bcedice(gt_pre2, target), 
                self.bcedice(gt_pre1, target), 
                self.bcedice(gt_pre0, target))
    

