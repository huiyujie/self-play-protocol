import random


def sample_settings(fixed_ids, failed_ids, all_combs):
    """
    Chooses one setting based on:
      40% from fixed_ids
      40% from failed_ids
      20% random from all_combs
    """
    r = random.random()
    total_ids = list(range(len(all_combs)))

    if r < 0.4:
        # 50%: pick from fixed_ids
        pool = list(fixed_ids)
        label = "fixed_ids"
    elif r < 0:
        # next 30%: pick from failed_ids
        pool = list(failed_ids)
        label = "failed_ids"
    else:
        # last 20%: pick from all_combs
        pool = total_ids
        label = "all_combs"

    if not pool:
        # fallback to all_combs if selected pool is empty
        pool = total_ids

    setting_id = random.choice(pool)
    print(f"pick setting from {label}, setting_id: {setting_id}")

    return setting_id, all_combs[setting_id]


def sample_settings_from_combs(combs_id, failed_ids, all_combs):
    """
    Sample a setting from the provided combinations.
    """
    if not combs_id:
        raise ValueError("No combinations provided to sample from.")

    r = random.random()
    if r < 0.5:
        # 50%: pick from combs_id
        pool = combs_id
        label = "combs_id"
    else:
        # 50%: pick from all_combs
        pool = failed_ids
        label = "failed_ids"

    if not pool:
        pool = combs_id

    setting_id = random.choice(pool)
    print(f"pick setting from {label}, setting_id: {setting_id}")

    return setting_id, all_combs[setting_id]
