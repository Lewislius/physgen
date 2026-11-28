"""IT3's two-arm joint text/physics CFG, with no independent physical scale."""


def description(scale=5.0, task='t2v'):
    return dict(kind='two_arm_joint_condition_cfg', scale=float(scale),
                formula=f'v = v_neg + {float(scale):g} * (v_pos - v_neg)',
                positive='own request with positive native text and physical C',
                negative='null native text and null physical C',
                task=task, separate_physical_guidance=False)


def guided_velocity(model, x, first, positive_text, negative_text, sigma,
                    content, groups, null_content, null_groups, times, *,
                    text_scale=5.0, physical_mode='normal'):
    positive, _ = model.velocity(x, first, positive_text, sigma, content,
                                groups, times, physical_mode=physical_mode)
    negative, _ = model.velocity(x, first, negative_text, sigma, null_content,
                                null_groups, times, physical_mode=physical_mode)
    return negative+text_scale*(positive-negative)
