"""Most recent observed continuation for the longest matching ordered suffix."""
def lookup(ids, eos):
    seen = {}; history = []; choice = []; length = []
    for token in map(int, ids):
        if token == eos:
            seen.clear(); history.clear(); choice.append(-1); length.append(0); continue
        for k in (2,4,8):
            if len(history)>=k: seen[tuple(history[-k:])]=token
        history=(history+[token])[-8:]
        for k in (8,4,2):
            if len(history)>=k and (key:=tuple(history[-k:])) in seen:
                choice.append(seen[key]);length.append(k);break
        else:
            choice.append(-1);length.append(0)
    return choice,length
