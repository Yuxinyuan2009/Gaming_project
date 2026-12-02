"""Strategy options shared by rooms and batch battles."""

BOT_MODES = {
    "estimate": ("估值竞价", "根据掉率、自己的线索和已公开报价估值。按预算选用仪器。"),
    "fixed": ("固定轮转", "报价在 666、667、668、669 之间循环。每个常规轮随机用一件未用过的仪器。"),
}


def default_bot_modes(count):
    return ["estimate" if offset == 0 else "fixed" for offset in range(count)]
