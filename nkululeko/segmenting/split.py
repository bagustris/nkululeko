"""Cut long speech segments into shorter ones."""


def split_segment(start, end, min_length, max_length):
    """Cut a segment into consecutive parts, without losing any of it.

    Args:
        start: start of the segment in seconds.
        end: end of the segment in seconds.
        min_length: if the rest after a cut is shorter than this, it is added
            to the part before.
        max_length: segments that are longer than this are cut.

    Returns:
        A list of (start, end). Segments that are not longer than max_length
        are returned as they are, even if they are shorter than min_length.
    """
    parts = []
    while end - start > max_length and end - (start + max_length) >= min_length:
        parts.append((start, start + max_length))
        start += max_length
    parts.append((start, end))
    return parts
