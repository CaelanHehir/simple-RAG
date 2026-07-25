from typing import List

import src.design.config as config
from src.design.data_models import MinimalSource


def get_start_indices(data: str) -> List[int]:
    """ Finds the index value for the first character of each line.

    Args:
        data: A python or markdown file content as as string.
    Returns:
        A list of indices.
    """
    start_indices = [0]
    for line in data.splitlines(True):
        start_indices.append(start_indices[-1] + len(line))
    return start_indices


def split_py_chunks(chunk: MinimalSource) -> List[MinimalSource]:
    """ Splits python code chunks further if they are still too large.

    Args:
        chunk: A MinimalSource instance containing the chunk data.
    Returns:
        A list of MinimalSources containing the resulting chunks
    """
    result = []
    start = chunk.first_character_index
    end = chunk.last_character_index

    while start < end:
        chunk_end = min(start + config.MAX_CHUNK_SIZE - 1, end)
        result.append(MinimalSource(
            file_path=chunk.file_path,
            first_character_index=start,
            last_character_index=chunk_end))

        if chunk_end >= end:
            break
        start = chunk_end + 1 - config.OVERLAP

    return result


def split_md_chunks(data: str, chunks: List[MinimalSource],
                    chunk: MinimalSource) -> List[MinimalSource]:
    """ Splits markdown chunks while respecting heading hierarchy.

    Args:
        data: Markdown file content as a string.
        chunks: List of MinimalSource chunks to process.
        chunk: The current chunk to split.
    Returns:
        Updated list of MinimalSource chunks with markdown structure preserved.
    """
    def split_by_size(source_chunk: MinimalSource) -> List[MinimalSource]:
        """ Splits a chunk by maximum size with overlap.

        Args:
            source_chunk: The MinimalSource chunk to split.
        Returns:
            List of MinimalSource chunks, each within MAX_CHUNK_SIZE.
        """
        result = []
        start = source_chunk.first_character_index
        end = source_chunk.last_character_index

        while start < end:
            chunk_end = min(start + config.MAX_CHUNK_SIZE - 1, end)
            result.append(MinimalSource(file_path=source_chunk.file_path,
                                        first_character_index=start,
                                        last_character_index=chunk_end))

            if chunk_end >= end:
                break

            start = chunk_end + 1 - config.OVERLAP

        return result

    def heading_title(line: str) -> int:
        """ Determines the heading level of a markdown line.

        Args:
            line: A line of markdown text.
        Returns:
            The heading level (1-6) if line is a valid heading, 0 otherwise.
        """
        if not line.startswith("#"):
            return 0

        title = 0
        while title < len(line) and line[title] == "#":
            title += 1

        if title == 0 or title > 6:
            return 0

        if title < len(line) and line[title] == " ":
            return title

        return 0

    def split_markdown(source_chunk: MinimalSource) -> List[MinimalSource]:
        """ Recursively splits markdown chunk respecting heading hierarchy.

        Args:
            source_chunk: The MinimalSource chunk to split by markdown
                          structure.
        Returns:
            List of MinimalSource chunks respecting markdown hierarchy.
        """
        chunk_data = data[source_chunk.first_character_index:
                          source_chunk.last_character_index]
        lines = chunk_data.splitlines(True)

        title = heading_title(lines[0])
        if title == 0:
            return split_by_size(source_chunk)

        for next_title in range(title + 1, 7):
            separator = "#" * next_title + " "
            subchunks = []
            segment_start = source_chunk.first_character_index
            relative_index = 0
            found_subheading = False

            for line in lines:
                if line.startswith(separator) and relative_index > 0:
                    split_point = (source_chunk.first_character_index +
                                   relative_index)
                    subchunks.append(MinimalSource(
                        file_path=source_chunk.file_path,
                        first_character_index=segment_start,
                        last_character_index=split_point - 1))
                    segment_start = split_point
                    found_subheading = True

                relative_index += len(line)

            if found_subheading:
                subchunks.append(MinimalSource(
                    file_path=source_chunk.file_path,
                    first_character_index=segment_start,
                    last_character_index=source_chunk.last_character_index)
                    )

                final_chunks = []
                for subchunk in subchunks:
                    if ((subchunk.last_character_index -
                         subchunk.first_character_index) >
                            config.MAX_CHUNK_SIZE):
                        final_chunks.extend(split_markdown(subchunk))
                    else:
                        final_chunks.append(subchunk)
                return final_chunks

        return split_by_size(source_chunk)

    split_chunks = split_markdown(chunk)
    chunk_index = chunks.index(chunk)
    chunks[chunk_index:chunk_index + 1] = split_chunks
    return chunks


def verify_chunks(chunks: List[MinimalSource]) -> List[MinimalSource]:
    """ Checks that every chunk is within the size limit, and further
        splits them if not.

    Args:
        chunks: A list of MinimalSources that may or may not be valid.
    Returns:
        A list of MinimalSources that are definitely valid this time.
    """
    i = 0
    while i < len(chunks):
        chunk = chunks[i]
        size = chunk.last_character_index - chunk.first_character_index
        if size > config.MAX_CHUNK_SIZE:
            if chunk.file_path.endswith(".py"):
                chunks[i:i + 1] = split_py_chunks(chunk)
                continue
            if chunk.file_path.endswith(".md"):
                with open(chunk.file_path) as f:
                    data = f.read()
                split_md_chunks(data, chunks, chunk)
                continue
        i += 1
    return chunks
