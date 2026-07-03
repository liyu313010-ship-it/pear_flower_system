# -*- coding: utf-8 -*-
"""API 请求与响应的 Pydantic 数据结构。"""

from typing import List, Optional

from pydantic import BaseModel, Field

# ========== 标注相关模型 ==========

class AnnotationCreate(BaseModel):
    """创建/更新标注的请求模型"""
    id: Optional[str] = Field(None, description="标注ID，为空则自动生成")
    class_id: int = Field(..., description="类别ID: 0=未授粉, 1=已授粉, 2=花蕾（优先级: 0>2>1）")
    class_name: Optional[str] = Field(None, description="类别名称")
    bbox: List[float] = Field(..., description="边界框 [x_center, y_center, width, height]，YOLO归一化格式")


class AnnotationResponse(BaseModel):
    """标注响应模型"""
    id: str = Field(..., description="标注ID")
    class_id: int = Field(..., description="类别ID")
    class_name: str = Field(..., description="类别名称")
    bbox: List[float] = Field(..., description="边界框")


class AnnotationSaveRequest(BaseModel):
    """保存标注的请求模型"""
    annotations: List[AnnotationCreate] = Field(..., description="标注列表")
    image_width: Optional[int] = Field(None, description="图片宽度（像素），为空则自动获取")
    image_height: Optional[int] = Field(None, description="图片高度（像素），为空则自动获取")


class AnnotationData(BaseModel):
    """单张图片的完整标注数据"""
    image_id: str = Field(..., description="图片ID")
    image_width: int = Field(..., description="图片宽度（像素）")
    image_height: int = Field(..., description="图片高度（像素）")
    annotations: List[AnnotationResponse] = Field(default_factory=list, description="标注列表")


# ========== 检测结果模型 ==========

class DetectionResult(BaseModel):
    """单个检测结果"""
    bbox: List[float] = Field(..., description="边界框 [x, y, w, h]，像素坐标")
    confidence: float = Field(..., description="置信度")
    class_id: int = Field(..., description="类别ID")
    class_name: str = Field(..., description="类别名称")
    class_name_cn: Optional[str] = Field(None, description="类别中文名称")


class DetectionResponse(BaseModel):
    """检测接口响应模型"""
    image_id: Optional[str] = Field(None, description="图片ID")
    detections: List[DetectionResult] = Field(default_factory=list, description="检测结果列表")
    annotated_image: Optional[str] = Field(None, description="带标注的图片（base64编码）")


# ========== 图片相关模型 ==========

class ImageInfo(BaseModel):
    """图片信息响应模型"""
    image_id: str = Field(..., description="图片ID")
    filename: str = Field(..., description="文件名")
    width: int = Field(..., description="图片宽度")
    height: int = Field(..., description="图片高度")
    file_size: int = Field(..., description="文件大小（字节）")
    upload_time: str = Field(..., description="上传时间")
    annotation_count: int = Field(0, description="标注数量")
    annotated: bool = Field(False, description="是否已有网页标注")
    source: str = Field("history", description="图片来源: upload/raw/reserve/history")
    source_group_id: Optional[str] = Field(None, description="采集组或公开数据观察记录ID")
    source_url: Optional[str] = Field(None, description="公开图片来源页面")
    source_license: Optional[str] = Field(None, description="公开图片许可证")
    in_training_set: bool = Field(False, description="是否已保存到人工训练库")
    dataset_split: Optional[str] = Field(None, description="当前数据划分: train/val/test")
    workflow_status: str = Field("unannotated", description="标注工作流状态")
    review_decision: str = Field("active", description="候选图片审核状态: active/rejected")
    already_exists: bool = Field(False, description="本次上传是否命中已有图片")


class ImageListResponse(BaseModel):
    """图片列表响应模型"""
    total: int = Field(..., description="总数")
    page: int = Field(..., description="当前页码")
    page_size: int = Field(..., description="每页数量")
    items: List[ImageInfo] = Field(default_factory=list, description="图片列表")


class BatchDetectRequest(BaseModel):
    """批量检测请求模型"""
    image_ids: List[str] = Field(..., description="图片ID列表")
    confidence_threshold: Optional[float] = Field(None, description="置信度阈值，不填则使用默认值")


class BatchDetectResponse(BaseModel):
    """批量检测响应模型"""
    results: List[DetectionResponse] = Field(default_factory=list, description="检测结果列表")
    success_count: int = Field(0, description="成功数量")
    fail_count: int = Field(0, description="失败数量")


class ExportRequest(BaseModel):
    """导出请求模型"""
    image_ids: Optional[List[str]] = Field(None, description="指定图片ID列表，为空则导出全部")


class ImportResponse(BaseModel):
    """导入响应模型"""
    success_count: int = Field(0, description="成功导入数量")
    fail_count: int = Field(0, description="失败数量")
    errors: List[str] = Field(default_factory=list, description="错误信息列表")
