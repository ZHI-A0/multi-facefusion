from typing import Any, Dict, Iterable, Optional, Tuple

FaceMapping = Dict[int, int]


def normalize_face_mapping(raw_mapping: Any) -> FaceMapping:
	mapping: FaceMapping = {}

	if isinstance(raw_mapping, dict):
		for key, value in raw_mapping.items():
			target_index = _coerce_int(key)
			source_index = _coerce_int(value)
			if target_index is None or source_index is None:
				continue
			if target_index < 0 or source_index < 0:
				continue
			mapping[target_index] = source_index
		return mapping

	if isinstance(raw_mapping, Iterable):
		for entry in raw_mapping:
			target_index, source_index = _extract_mapping_pair(entry)
			if target_index is None or source_index is None:
				continue
			if target_index < 0 or source_index < 0:
				continue
			mapping[target_index] = source_index

	return mapping


def _extract_mapping_pair(entry: Any) -> Tuple[Optional[int], Optional[int]]:
	if isinstance(entry, (list, tuple)) and len(entry) == 2:
		return _coerce_int(entry[0]), _coerce_int(entry[1])
	if isinstance(entry, dict):
		return _coerce_int(entry.get('target_index')), _coerce_int(entry.get('source_index'))
	return None, None


def _coerce_int(value: Any) -> Optional[int]:
	try:
		return int(value)
	except (TypeError, ValueError):
		return None
