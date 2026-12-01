"""Combined 128-row logit tiles and 8192-row weight-gradient products."""
from paired_ce import ExplicitCE
from lifetime_ce import forward as head_forward
from subtile_ce import subtile_ce
from vocab_dw import vocab_dw


class JointCE(ExplicitCE):
    release_weight=False

    @classmethod
    def forward(cls,ctx,h,weight,y,fn,check):
        if fn is not subtile_ce:raise ValueError('JointCE requires subtile_ce')
        return head_forward(ctx,h,weight,y,fn,check,False,None,vocab_dw,release_weight=cls.release_weight)


class ReleaseJointCE(JointCE):
    release_weight=True
