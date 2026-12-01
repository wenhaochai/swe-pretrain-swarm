"""Combined 128-row logit tiles and 8192-row weight-gradient products."""
from paired_ce import ExplicitCE
from lifetime_ce import forward as head_forward
from subtile_ce import subtile_ce
from vocab_dw import vocab_dw
from subtile_reuse import subtile_reuse


class JointCE(ExplicitCE):
    release_weight=False
    kernel=staticmethod(subtile_ce)

    @classmethod
    def forward(cls,ctx,h,weight,y,fn,check):
        if fn is not cls.kernel:raise ValueError(f'{cls.__name__} requires {cls.kernel.__name__}')
        return head_forward(ctx,h,weight,y,fn,check,False,None,vocab_dw,release_weight=cls.release_weight)


class ReleaseJointCE(JointCE):
    release_weight=True


class ReleaseReuseCE(ReleaseJointCE):
    kernel=staticmethod(subtile_reuse)
