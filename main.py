from ultralytics import YOLO

if __name__ == '__main__':
    # 训练  
    # model = YOLO(r"multimodal_models/v12/中间融合.yaml")
    # model.train(data=r"ultralytics/cfg/datasets/mydata.yaml",epochs=50,batch=1)

    # 验证
    model = YOLO(r"runs\detect\train\weights\best.pt")
    model.val(data=r"ultralytics/cfg/datasets/mydata.yaml",batch=1)

    # 检测
    model = YOLO(r"runs\detect\train\weights\best.pt")
    model.predict(source=r"datasets/llvip/images/val", save=True)  # 只需要写RGB图片的路径
