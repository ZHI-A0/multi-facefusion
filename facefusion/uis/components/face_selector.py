from typing import Dict, List, Optional, Tuple

import cv2
import gradio
import numpy
from gradio_rangeslider import RangeSlider

import facefusion.choices
from facefusion import state_manager, translator
from facefusion.common_helper import calculate_float_step, calculate_int_step
from facefusion.face_analyser import get_many_faces, get_one_face
from facefusion.face_mapping import normalize_face_mapping
from facefusion.face_selector import sort_and_filter_faces, sort_faces_by_order
from facefusion.face_store import clear_static_faces
from facefusion.filesystem import filter_image_paths, has_image, is_image, is_video
from facefusion.types import FaceSelectorMode, FaceSelectorOrder, Gender, Race, VisionFrame
from facefusion.uis.core import get_ui_component, get_ui_components, register_ui_component
from facefusion.uis.types import ComponentOptions
from facefusion.uis.ui_helper import convert_str_none
from facefusion.vision import fit_cover_frame, read_static_image, read_video_frame

SOURCE_COLOR_PALETTE = [
	(59, 130, 246),
	(16, 185, 129),
	(244, 63, 94),
	(245, 158, 11),
	(168, 85, 247),
	(20, 184, 166),
	(234, 179, 8)
]
THUMBNAIL_SIZE = (128, 128)
BASE_BORDER_THICKNESS = 2
HIGHLIGHT_BORDER_THICKNESS = 3

FACE_SELECTOR_MODE_DROPDOWN : Optional[gradio.Dropdown] = None
FACE_SELECTOR_ORDER_DROPDOWN : Optional[gradio.Dropdown] = None
FACE_SELECTOR_GENDER_DROPDOWN : Optional[gradio.Dropdown] = None
FACE_SELECTOR_RACE_DROPDOWN : Optional[gradio.Dropdown] = None
FACE_SELECTOR_AGE_RANGE_SLIDER : Optional[RangeSlider] = None
SOURCE_FACE_GALLERY : Optional[gradio.Gallery] = None
REFERENCE_FACE_POSITION_GALLERY : Optional[gradio.Gallery] = None
REFERENCE_FACE_DISTANCE_SLIDER : Optional[gradio.Slider] = None
APPLY_FACE_MAPPING_BUTTON : Optional[gradio.Button] = None
REBUILD_FACE_MAPPING_BUTTON : Optional[gradio.Button] = None


def render() -> None:
	global FACE_SELECTOR_MODE_DROPDOWN
	global FACE_SELECTOR_ORDER_DROPDOWN
	global FACE_SELECTOR_GENDER_DROPDOWN
	global FACE_SELECTOR_RACE_DROPDOWN
	global FACE_SELECTOR_AGE_RANGE_SLIDER
	global SOURCE_FACE_GALLERY
	global REFERENCE_FACE_POSITION_GALLERY
	global REFERENCE_FACE_DISTANCE_SLIDER
	global APPLY_FACE_MAPPING_BUTTON
	global REBUILD_FACE_MAPPING_BUTTON

	source_face_gallery_options : ComponentOptions =\
	{
		'label': translator.get('uis.source_face_gallery'),
		'object_fit': 'cover',
		'columns': 7,
		'allow_preview': False,
		'elem_classes': 'box-face-selector',
		'visible': 'reference' in state_manager.get_item('face_selector_mode')
	}
	if has_image(state_manager.get_item('source_paths')):
		source_face_gallery_options['value'] = get_source_gallery_items()

	reference_face_gallery_options : ComponentOptions =\
	{
		'label': translator.get('uis.reference_face_gallery'),
		'object_fit': 'cover',
		'columns': 7,
		'allow_preview': False,
		'elem_classes': 'box-face-selector',
		'visible': 'reference' in state_manager.get_item('face_selector_mode')
	}
	if is_image(state_manager.get_item('target_path')):
		reference_face_gallery_options['value'] = get_reference_gallery_items()
	if is_video(state_manager.get_item('target_path')):
		frame_number = state_manager.get_item('reference_frame_number') or 0
		reference_face_gallery_options['value'] = get_reference_gallery_items(frame_number)
	FACE_SELECTOR_MODE_DROPDOWN = gradio.Dropdown(
		label = translator.get('uis.face_selector_mode_dropdown'),
		choices = facefusion.choices.face_selector_modes,
		value = state_manager.get_item('face_selector_mode')
	)
	SOURCE_FACE_GALLERY = gradio.Gallery(**source_face_gallery_options)
	REFERENCE_FACE_POSITION_GALLERY = gradio.Gallery(**reference_face_gallery_options)
	with gradio.Row():
		APPLY_FACE_MAPPING_BUTTON = gradio.Button(
			value = translator.get('uis.apply_face_mapping_button'),
			variant = 'primary',
			size = 'sm',
			visible = 'reference' in state_manager.get_item('face_selector_mode')
		)
		REBUILD_FACE_MAPPING_BUTTON = gradio.Button(
			value = translator.get('uis.rebuild_face_mapping_button'),
			size = 'sm',
			visible = 'reference' in state_manager.get_item('face_selector_mode')
		)
	with gradio.Group():
		with gradio.Row():
			FACE_SELECTOR_ORDER_DROPDOWN = gradio.Dropdown(
				label = translator.get('uis.face_selector_order_dropdown'),
				choices = facefusion.choices.face_selector_orders,
				value = state_manager.get_item('face_selector_order')
			)
			FACE_SELECTOR_GENDER_DROPDOWN = gradio.Dropdown(
				label = translator.get('uis.face_selector_gender_dropdown'),
				choices = [ 'none' ] + facefusion.choices.face_selector_genders,
				value = state_manager.get_item('face_selector_gender') or 'none'
			)
			FACE_SELECTOR_RACE_DROPDOWN = gradio.Dropdown(
				label = translator.get('uis.face_selector_race_dropdown'),
				choices = [ 'none' ] + facefusion.choices.face_selector_races,
				value = state_manager.get_item('face_selector_race') or 'none'
			)
		with gradio.Row():
			face_selector_age_start = state_manager.get_item('face_selector_age_start') or facefusion.choices.face_selector_age_range[0]
			face_selector_age_end = state_manager.get_item('face_selector_age_end') or facefusion.choices.face_selector_age_range[-1]
			FACE_SELECTOR_AGE_RANGE_SLIDER = RangeSlider(
				label = translator.get('uis.face_selector_age_range_slider'),
				minimum = facefusion.choices.face_selector_age_range[0],
				maximum = facefusion.choices.face_selector_age_range[-1],
				value = (face_selector_age_start, face_selector_age_end),
				step = calculate_int_step(facefusion.choices.face_selector_age_range)
			)
	REFERENCE_FACE_DISTANCE_SLIDER = gradio.Slider(
		label = translator.get('uis.reference_face_distance_slider'),
		value = state_manager.get_item('reference_face_distance'),
		step = calculate_float_step(facefusion.choices.reference_face_distance_range),
		minimum = facefusion.choices.reference_face_distance_range[0],
		maximum = facefusion.choices.reference_face_distance_range[-1],
		visible = 'reference' in state_manager.get_item('face_selector_mode')
	)
	register_ui_component('face_selector_mode_dropdown', FACE_SELECTOR_MODE_DROPDOWN)
	register_ui_component('face_selector_order_dropdown', FACE_SELECTOR_ORDER_DROPDOWN)
	register_ui_component('face_selector_gender_dropdown', FACE_SELECTOR_GENDER_DROPDOWN)
	register_ui_component('face_selector_race_dropdown', FACE_SELECTOR_RACE_DROPDOWN)
	register_ui_component('face_selector_age_range_slider', FACE_SELECTOR_AGE_RANGE_SLIDER)
	register_ui_component('source_face_gallery', SOURCE_FACE_GALLERY)
	register_ui_component('reference_face_position_gallery', REFERENCE_FACE_POSITION_GALLERY)
	register_ui_component('reference_face_distance_slider', REFERENCE_FACE_DISTANCE_SLIDER)
	register_ui_component('apply_face_mapping_button', APPLY_FACE_MAPPING_BUTTON)
	register_ui_component('rebuild_face_mapping_button', REBUILD_FACE_MAPPING_BUTTON)


def listen() -> None:
	FACE_SELECTOR_MODE_DROPDOWN.change(update_face_selector_mode, inputs = FACE_SELECTOR_MODE_DROPDOWN, outputs = [ SOURCE_FACE_GALLERY, REFERENCE_FACE_POSITION_GALLERY, REFERENCE_FACE_DISTANCE_SLIDER, APPLY_FACE_MAPPING_BUTTON, REBUILD_FACE_MAPPING_BUTTON ])
	FACE_SELECTOR_ORDER_DROPDOWN.change(update_face_selector_order, inputs = FACE_SELECTOR_ORDER_DROPDOWN, outputs = [ SOURCE_FACE_GALLERY, REFERENCE_FACE_POSITION_GALLERY ])
	FACE_SELECTOR_GENDER_DROPDOWN.change(update_face_selector_gender, inputs = FACE_SELECTOR_GENDER_DROPDOWN, outputs = [ SOURCE_FACE_GALLERY, REFERENCE_FACE_POSITION_GALLERY ])
	FACE_SELECTOR_RACE_DROPDOWN.change(update_face_selector_race, inputs = FACE_SELECTOR_RACE_DROPDOWN, outputs = [ SOURCE_FACE_GALLERY, REFERENCE_FACE_POSITION_GALLERY ])
	FACE_SELECTOR_AGE_RANGE_SLIDER.release(update_face_selector_age_range, inputs = FACE_SELECTOR_AGE_RANGE_SLIDER, outputs = [ SOURCE_FACE_GALLERY, REFERENCE_FACE_POSITION_GALLERY ])
	REFERENCE_FACE_DISTANCE_SLIDER.release(update_reference_face_distance, inputs = REFERENCE_FACE_DISTANCE_SLIDER)

	preview_frame_slider = get_ui_component('preview_frame_slider')
	if preview_frame_slider:
		REFERENCE_FACE_POSITION_GALLERY.select(update_reference_frame_number, inputs = preview_frame_slider)
		REFERENCE_FACE_POSITION_GALLERY.select(update_reference_face_position, outputs = [ SOURCE_FACE_GALLERY, REFERENCE_FACE_POSITION_GALLERY ], show_progress = 'hidden')
		if SOURCE_FACE_GALLERY:
			SOURCE_FACE_GALLERY.select(update_source_face_position, outputs = [ SOURCE_FACE_GALLERY, REFERENCE_FACE_POSITION_GALLERY ], show_progress = 'hidden')
	else:
		REFERENCE_FACE_POSITION_GALLERY.select(update_reference_face_position, outputs = [ SOURCE_FACE_GALLERY, REFERENCE_FACE_POSITION_GALLERY ], show_progress = 'hidden')
		if SOURCE_FACE_GALLERY:
			SOURCE_FACE_GALLERY.select(update_source_face_position, outputs = [ SOURCE_FACE_GALLERY, REFERENCE_FACE_POSITION_GALLERY ], show_progress = 'hidden')

	if REBUILD_FACE_MAPPING_BUTTON:
		REBUILD_FACE_MAPPING_BUTTON.click(rebuild_face_mapping, outputs = [ SOURCE_FACE_GALLERY, REFERENCE_FACE_POSITION_GALLERY ], show_progress = 'hidden')

	for ui_component in get_ui_components(
	[
		'source_audio',
		'source_image'
	]):
		for method in [ 'change', 'clear' ]:
			if preview_frame_slider:
				getattr(ui_component, method)(clear_face_mapping_and_update_galleries, inputs = preview_frame_slider, outputs = [ SOURCE_FACE_GALLERY, REFERENCE_FACE_POSITION_GALLERY ])
			else:
				getattr(ui_component, method)(clear_face_mapping_and_update_galleries, outputs = [ SOURCE_FACE_GALLERY, REFERENCE_FACE_POSITION_GALLERY ])

	for ui_component in get_ui_components(
	[
		'target_image',
		'target_video'
	]):
		for method in [ 'change', 'clear' ]:
			getattr(ui_component, method)(clear_target_selection_and_update_galleries, outputs = [ SOURCE_FACE_GALLERY, REFERENCE_FACE_POSITION_GALLERY ])

	for ui_component in get_ui_components(
	[
		'face_detector_model_dropdown',
		'face_detector_size_dropdown',
		'face_detector_angles_checkbox_group'
	]):
		ui_component.change(clear_and_update_reference_position_gallery, outputs = [ SOURCE_FACE_GALLERY, REFERENCE_FACE_POSITION_GALLERY ])

	face_detector_score_slider = get_ui_component('face_detector_score_slider')
	if face_detector_score_slider:
		face_detector_score_slider.release(clear_and_update_reference_position_gallery, outputs = [ SOURCE_FACE_GALLERY, REFERENCE_FACE_POSITION_GALLERY ])

	preview_frame_slider = get_ui_component('preview_frame_slider')
	if preview_frame_slider:
		for method in [ 'change', 'release' ]:
			getattr(preview_frame_slider, method)(update_reference_position_gallery, inputs = preview_frame_slider, outputs = REFERENCE_FACE_POSITION_GALLERY, show_progress = 'hidden')


def update_face_selector_mode(face_selector_mode : FaceSelectorMode) -> Tuple[gradio.Gallery, gradio.Gallery, gradio.Slider, gradio.Button, gradio.Button]:
	state_manager.set_item('face_selector_mode', face_selector_mode)
	is_reference = face_selector_mode == 'reference'
	if not is_reference:
		clear_face_mapping_state()
	return update_source_position_gallery(visible = is_reference), update_reference_position_gallery(visible = is_reference), gradio.Slider(visible = is_reference), gradio.Button(visible = is_reference), gradio.Button(visible = is_reference)


def update_face_selector_order(face_analyser_order : FaceSelectorOrder) -> Tuple[gradio.Gallery, gradio.Gallery]:
	state_manager.set_item('face_selector_order', convert_str_none(face_analyser_order))
	clear_face_mapping_state()
	return update_face_mapping_galleries()


def update_face_selector_gender(face_selector_gender : Gender) -> Tuple[gradio.Gallery, gradio.Gallery]:
	state_manager.set_item('face_selector_gender', convert_str_none(face_selector_gender))
	clear_face_mapping_state()
	return update_face_mapping_galleries()


def update_face_selector_race(face_selector_race : Race) -> Tuple[gradio.Gallery, gradio.Gallery]:
	state_manager.set_item('face_selector_race', convert_str_none(face_selector_race))
	clear_face_mapping_state()
	return update_face_mapping_galleries()


def update_face_selector_age_range(face_selector_age_range : Tuple[float, float]) -> Tuple[gradio.Gallery, gradio.Gallery]:
	face_selector_age_start, face_selector_age_end = face_selector_age_range
	state_manager.set_item('face_selector_age_start', int(face_selector_age_start))
	state_manager.set_item('face_selector_age_end', int(face_selector_age_end))
	clear_face_mapping_state()
	return update_face_mapping_galleries()


def update_reference_face_position(event : gradio.SelectData) -> Tuple[gradio.Gallery, gradio.Gallery]:
	state_manager.set_item('reference_face_position', event.index)
	source_image_paths = get_source_image_paths()
	source_face_position = get_source_face_position(len(source_image_paths))
	if source_face_position is not None:
		add_face_mapping(source_face_position, event.index)
	frame_number = state_manager.get_item('reference_frame_number') or 0
	return update_source_position_gallery(), update_reference_position_gallery(frame_number)


def update_source_face_position(event : gradio.SelectData) -> Tuple[gradio.Gallery, gradio.Gallery]:
	source_image_paths = get_source_image_paths()
	source_total = len(source_image_paths)
	current_position = get_source_face_position(source_total)
	if current_position == event.index:
		state_manager.set_item('source_face_position', None)
	else:
		state_manager.set_item('source_face_position', event.index)
	frame_number = state_manager.get_item('reference_frame_number') or 0
	return update_source_position_gallery(), update_reference_position_gallery(frame_number)


def clear_reference_face_position() -> None:
	state_manager.set_item('reference_face_position', 0)


def update_reference_face_distance(reference_face_distance : float) -> None:
	state_manager.set_item('reference_face_distance', reference_face_distance)


def update_reference_frame_number(reference_frame_number : int = 0) -> None:
	state_manager.set_item('reference_frame_number', reference_frame_number)


def clear_reference_frame_number() -> None:
	state_manager.set_item('reference_frame_number', 0)


def clear_face_mapping_state() -> None:
	state_manager.set_item('face_mapping', {})
	state_manager.set_item('source_face_position', None)


def clear_face_mapping_and_update_galleries(frame_number : int = 0) -> Tuple[gradio.Gallery, gradio.Gallery]:
	clear_face_mapping_state()
	return update_face_mapping_galleries(frame_number)


def clear_target_selection_and_update_galleries(frame_number : int = 0) -> Tuple[gradio.Gallery, gradio.Gallery]:
	clear_reference_frame_number()
	clear_reference_face_position()
	clear_face_mapping_state()
	return update_face_mapping_galleries(frame_number)


def rebuild_face_mapping(frame_number : int = 0) -> Tuple[gradio.Gallery, gradio.Gallery]:
	clear_face_mapping_state()
	return update_face_mapping_galleries(frame_number)


def clear_and_update_reference_position_gallery() -> Tuple[gradio.Gallery, gradio.Gallery]:
	clear_static_faces()
	clear_face_mapping_state()
	return update_face_mapping_galleries()


def update_face_mapping_galleries(frame_number : int = 0) -> Tuple[gradio.Gallery, gradio.Gallery]:
	return update_source_position_gallery(), update_reference_position_gallery(frame_number)


def update_reference_position_gallery(frame_number : int = 0, visible : Optional[bool] = None) -> gradio.Gallery:
	gallery_items = get_reference_gallery_items(frame_number)
	update_kwargs : Dict[str, object] = { 'value': gallery_items or None }
	if visible is not None:
		update_kwargs['visible'] = visible
	return gradio.Gallery(**update_kwargs)


def update_source_position_gallery(visible : Optional[bool] = None) -> gradio.Gallery:
	gallery_items = get_source_gallery_items()
	update_kwargs : Dict[str, object] = { 'value': gallery_items or None }
	if visible is not None:
		update_kwargs['visible'] = visible
	return gradio.Gallery(**update_kwargs)


def get_face_mapping() -> Dict[int, int]:
	return normalize_face_mapping(state_manager.get_item('face_mapping'))


def add_face_mapping(source_index : int, target_index : int) -> None:
	face_mapping = get_face_mapping()
	if target_index not in face_mapping:
		face_mapping[target_index] = source_index
		state_manager.set_item('face_mapping', face_mapping)


def get_source_image_paths() -> List[str]:
	return filter_image_paths(state_manager.get_item('source_paths'))


def get_source_face_position(source_total : int) -> Optional[int]:
	source_face_position = state_manager.get_item('source_face_position')
	if source_face_position is None:
		return None
	try:
		source_face_position = int(source_face_position)
	except (TypeError, ValueError):
		state_manager.set_item('source_face_position', None)
		return None
	if source_face_position < 0 or source_face_position >= source_total:
		state_manager.set_item('source_face_position', None)
		return None
	return source_face_position


def resolve_reference_frame_number(frame_number : int) -> int:
	if get_face_mapping():
		reference_frame_number = state_manager.get_item('reference_frame_number')
		if isinstance(reference_frame_number, int):
			return reference_frame_number
	return frame_number


def get_source_gallery_items() -> Optional[List[Tuple[VisionFrame, str]]]:
	source_image_paths = get_source_image_paths()
	if not source_image_paths:
		return None
	return build_source_gallery_items(source_image_paths)


def get_reference_gallery_items(frame_number : int = 0) -> Optional[List[Tuple[VisionFrame, str]]]:
	if is_image(state_manager.get_item('target_path')):
		target_vision_frame = read_static_image(state_manager.get_item('target_path'))
		if target_vision_frame is None:
			return None
		return build_target_gallery_items(target_vision_frame)
	if is_video(state_manager.get_item('target_path')):
		resolved_frame_number = resolve_reference_frame_number(frame_number)
		target_vision_frame = read_video_frame(state_manager.get_item('target_path'), resolved_frame_number)
		if target_vision_frame is None:
			return None
		return build_target_gallery_items(target_vision_frame)
	return None


def build_source_gallery_items(source_image_paths : List[str]) -> List[Tuple[VisionFrame, str]]:
	face_mapping = get_face_mapping()
	targets_by_source = invert_face_mapping(face_mapping, len(source_image_paths))
	selected_source = get_source_face_position(len(source_image_paths))
	gallery_items : List[Tuple[VisionFrame, str]] = []

	for index, source_image_path in enumerate(source_image_paths):
		thumbnail = create_source_thumbnail(source_image_path)
		if thumbnail is None:
			thumbnail = create_blank_thumbnail()
		label = 'S' + str(index + 1)
		mapped_targets = targets_by_source.get(index)
		if mapped_targets:
			label += ' -> ' + ', '.join([ 'T' + str(target_index + 1) for target_index in mapped_targets ])
		border_color = get_source_color(index)
		thumbnail = apply_border(thumbnail, border_color, BASE_BORDER_THICKNESS)
		if selected_source is not None and index == selected_source:
			thumbnail = apply_border(thumbnail, border_color, HIGHLIGHT_BORDER_THICKNESS, inset = BASE_BORDER_THICKNESS + 1)
		gallery_items.append((thumbnail, label))

	return gallery_items


def build_target_gallery_items(target_vision_frame : VisionFrame) -> List[Tuple[VisionFrame, str]]:
	gallery_vision_frames = extract_gallery_frames(target_vision_frame)
	source_total = len(get_source_image_paths())
	face_mapping = filter_face_mapping(get_face_mapping(), source_total, len(gallery_vision_frames))
	selected_source = get_source_face_position(source_total)
	gallery_items : List[Tuple[VisionFrame, str]] = []

	for index, gallery_frame in enumerate(gallery_vision_frames):
		mapped_source = face_mapping.get(index)
		label = 'T' + str(index + 1)
		if mapped_source is not None:
			label += ' <- S' + str(mapped_source + 1)
		if mapped_source is not None:
			border_color = get_source_color(mapped_source)
			gallery_frame = apply_border(gallery_frame, border_color, BASE_BORDER_THICKNESS)
			if selected_source is not None and mapped_source == selected_source:
				gallery_frame = apply_border(gallery_frame, border_color, HIGHLIGHT_BORDER_THICKNESS, inset = BASE_BORDER_THICKNESS + 1)
		gallery_items.append((gallery_frame, label))

	return gallery_items


def invert_face_mapping(face_mapping : Dict[int, int], source_total : int) -> Dict[int, List[int]]:
	targets_by_source : Dict[int, List[int]] = {}

	for target_index, source_index in face_mapping.items():
		if source_index < 0 or source_index >= source_total:
			continue
		targets_by_source.setdefault(source_index, []).append(target_index)

	for target_indices in targets_by_source.values():
		target_indices.sort()

	return targets_by_source


def filter_face_mapping(face_mapping : Dict[int, int], source_total : int, target_total : int) -> Dict[int, int]:
	filtered_mapping : Dict[int, int] = {}

	for target_index, source_index in face_mapping.items():
		if target_index < 0 or source_index < 0:
			continue
		if source_index >= source_total or target_index >= target_total:
			continue
		filtered_mapping[target_index] = source_index

	return filtered_mapping


def get_source_color(source_index : int) -> Tuple[int, int, int]:
	return SOURCE_COLOR_PALETTE[source_index % len(SOURCE_COLOR_PALETTE)]


def create_face_thumbnail(target_vision_frame : VisionFrame, face : object) -> VisionFrame:
	start_x, start_y, end_x, end_y = map(int, face.bounding_box)
	padding_x = int((end_x - start_x) * 0.25)
	padding_y = int((end_y - start_y) * 0.25)
	start_x = max(0, start_x - padding_x)
	start_y = max(0, start_y - padding_y)
	end_x = max(0, end_x + padding_x)
	end_y = max(0, end_y + padding_y)
	crop_vision_frame = target_vision_frame[start_y:end_y, start_x:end_x]
	crop_vision_frame = fit_cover_frame(crop_vision_frame, THUMBNAIL_SIZE)
	crop_vision_frame = cv2.cvtColor(crop_vision_frame, cv2.COLOR_BGR2RGB)
	return crop_vision_frame


def create_image_thumbnail(vision_frame : VisionFrame) -> VisionFrame:
	thumb_frame = fit_cover_frame(vision_frame, THUMBNAIL_SIZE)
	thumb_frame = cv2.cvtColor(thumb_frame, cv2.COLOR_BGR2RGB)
	return thumb_frame


def create_source_thumbnail(source_image_path : str) -> Optional[VisionFrame]:
	source_vision_frame = read_static_image(source_image_path)
	if source_vision_frame is None:
		return None

	source_faces = get_many_faces([ source_vision_frame ])
	source_faces = sort_faces_by_order(source_faces, 'large-small')
	source_face = get_one_face(source_faces)
	if source_face:
		return create_face_thumbnail(source_vision_frame, source_face)
	return create_image_thumbnail(source_vision_frame)


def create_blank_thumbnail() -> VisionFrame:
	return numpy.zeros((THUMBNAIL_SIZE[1], THUMBNAIL_SIZE[0], 3), dtype = numpy.uint8)


def apply_border(vision_frame : VisionFrame, color : Tuple[int, int, int], thickness : int, inset : int = 0) -> VisionFrame:
	height, width = vision_frame.shape[:2]
	start = inset
	end_x = max(start, width - inset - 1)
	end_y = max(start, height - inset - 1)
	cv2.rectangle(vision_frame, (start, start), (end_x, end_y), color, thickness)
	return vision_frame


def extract_gallery_frames(target_vision_frame : VisionFrame) -> List[VisionFrame]:
	gallery_vision_frames : List[VisionFrame] = []
	faces = get_many_faces([ target_vision_frame ])
	faces = sort_and_filter_faces(faces)

	for face in faces:
		gallery_vision_frames.append(create_face_thumbnail(target_vision_frame, face))

	return gallery_vision_frames
