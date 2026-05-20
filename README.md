# Face Engine Service Template

这是一个可直接运行的人脸引擎模板，接口与主系统当前配置对齐：

- `POST /engine/extract`
- `POST /engine/verify`
- `GET /health`

> 服务只使用真实 ONNX 模型。embedding 或活体模型未加载时，识别接口会返回 503，不会回退到灰度特征或亮度/对比度判断。

## 1. 准备模型

`w600k_r50.onnx` 大于 GitHub 普通文件限制，仓库不直接提交该文件。首次启动前先下载模型：

```bash
./scripts/download-models.sh
```

脚本会准备：

- `models/w600k_r50.onnx`
- `models/liveness_facenox.onnx`

## 2. 启动（Docker）

```bash
docker compose up -d --build
```

检查健康状态：

```bash
curl http://127.0.0.1:9000/health
```

## 3. 对接后端

确保主系统配置（`steamytime-admin/src/main/resources/application.yml`）为：

- `face.engine.base-url: http://127.0.0.1:9000`
- `face.engine.extract-path: /engine/extract`
- `face.engine.verify-path: /engine/verify`

## 4. 测试接口

### extract

```bash
curl -X POST http://127.0.0.1:9000/engine/extract \
  -H "Content-Type: application/json" \
  -d '{"imageBase64":"<base64>"}'
```

返回结构示例：

```json
{
  "code": 200,
  "msg": "success",
  "data": {
    "embedding": "[0.123,...]",
    "qualityScore": 65.23,
    "liveness": true
  }
}
```

### verify

```bash
curl -X POST http://127.0.0.1:9000/engine/verify \
  -H "Content-Type: application/json" \
  -d '{"imageBase64":"<base64>","faceEmbedding":"[0.123,...]"}'
```

返回结构示例：

```json
{
  "code": 200,
  "msg": "success",
  "data": {
    "score": 0.87,
    "threshold": 0.8,
    "liveness": true,
    "pass": true
  }
}
```

## 5. 接入真实模型

将模型放到：

- `face-engine/models/w600k_r50.onnx`
- `face-engine/models/liveness_facenox.onnx`

服务会根据 `docker-compose.yml` 中的环境变量自动加载：

- `EMBED_MODEL_PATH`
- `LIVENESS_MODEL_PATH`

两个模型都必须加载成功，`/engine/extract` 和 `/engine/verify` 才会执行。
活体模型会先检测最大人脸。二分类 Facenox 模型使用 1.5 倍人脸框、128x128 RGB letterbox 输入，并按 `real_logit - spoof_logit` 判定；三分类 MiniFASNet 模型使用 2.7 倍人脸框、80x80 BGR 输入。活体判定使用 `LIVENESS_THRESHOLD`，默认 `0.50`。

## 6. 8G CPU 机器建议

- `workers=1`
- `ORT_INTRA_THREADS=2`
- `ORT_INTER_THREADS=1`
- 图像输入控制在 640 边长以内
