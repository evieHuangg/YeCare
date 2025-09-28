import cv2
import numpy as np
import tensorflow as tf
import json
import RPi.GPIO as GPIO
import time
from gtts import gTTS
import subprocess
import tempfile
import sys
from flask import Flask, request, abort
from linebot import LineBotApi
from linebot.models import TextMessage, TextSendMessage
from linebot.v3 import WebhookHandler
from linebot.v3.exceptions import InvalidSignatureError
from linebot.v3.webhooks import MessageEvent, TextMessageContent, PostbackEvent
from linebot.v3.messaging import (
    Configuration,
    ApiClient,
    MessagingApi,
    ReplyMessageRequest,
    TextMessage,
    TemplateMessage,
    ButtonsTemplate,
    PostbackAction
)

# Buzzer setup
BUZZ_PIN = 16
GPIO.setmode(GPIO.BOARD)
GPIO.setup(BUZZ_PIN, GPIO.OUT)
pwm = GPIO.PWM(BUZZ_PIN, 440)
pwm.start(0)

# LINE Bot setup
channel_access_token = 'DM+UqaoNmcVAuA9EUH4RIsOxCuthCctAfOUWL/YYjPIUM6E2qSze1ZuYkvNpVm48OlCjNSvg16ZcdEAFWEYkZDPJbjYoAm1mYAbEA5tTuWLFbhkJUnB9MSFqTITPuNvOhJ0DYhm51/VXJBoZUZqdqgdB04t89/1O/w1cDnyilFU='
channel_secret = '06c3fc8f4c71cf289ca345a59b0239cd'

if channel_secret is None:
    print('Specify LINE_CHANNEL_SECRET as environment variable.')
    sys.exit(1)
if channel_access_token is None:
    print('Specify LINE_CHANNEL_ACCESS_TOKEN as environment variable.')
    sys.exit(1)

handler = WebhookHandler(channel_secret)
configuration = Configuration(
    access_token=channel_access_token
)

app = Flask(__name__)
user_id = 'Uaaa5f49c2178d9a7dc200c2b1aafab77'

def play_audio(text):
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=True) as temp_file:
        temp_path = temp_file.name
        tts = gTTS(text=text, lang="zh-TW")
        tts.save(temp_path)
        try:
            subprocess.run(
                ["cvlc", "--play-and-exit", temp_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            print("VLC is not installed or not found in PATH.")

def send_line_message(user_id, message):
    try:
        line_bot_api = LineBotApi(channel_access_token)  # Use LineBotApi
        line_bot_api.push_message(
            to=user_id,
            messages=[TextSendMessage(text=message)] # 改成 TextSendMessage
        )
    except Exception as e:
        print(f"Error sending message: {e}")

def send_start_prompt(reply_token):
    with ApiClient(configuration) as api_client:
        line_bot_api = MessagingApi(api_client)
        buttons_template = ButtonsTemplate(
            text="是否開始使用YeCare?",
            actions=[
                PostbackAction(label="是", data="start_yes"),
                PostbackAction(label="否", data="start_no")
            ]
        )
        template_message = TemplateMessage(
            alt_text="是否開始使用YeCare?",
            template=buttons_template
        )
        line_bot_api.reply_message_with_http_info(
            ReplyMessageRequest(
                reply_token=reply_token,
                messages=[template_message]
            )
        )

def get_user_type():
    try:
        age = int(input("請輸入年齡："))
        is_pregnant = input("是否懷孕？(y/n)：").strip() == "y"
        is_living_alone = input("是否獨居？(y/n)：").strip() == "y"

        if age <= 12:
            return "兒童"
        elif is_pregnant:
            return "孕婦"
        elif is_living_alone:
            return "獨居"
        else:
            return "成人"
    except ValueError:
        print("輸入有誤，請重新輸入。")
        return get_user_type()

def choking_alert(user_type):
    pwm.ChangeDutyCycle(50)
    time.sleep(1)
    pwm.ChangeDutyCycle(0)

    if user_type == "兒童":
        message = "從背後環抱住孩子，一手握拳拇指對準孩子的肚臍與胸骨間，另一手包覆住拳頭握緊，雙手往內、往上施力五次，反覆動作直到孩子咳出異物。"
    elif user_type == "成人":
        message = "站在使用者背後呈弓箭步，前腳放在使用者雙腳間，一手握住另一手拳頭，置於肚臍與劍突中間，雙手往內、往上施力五次，反覆動作直到使用者咳出異物。"
    elif user_type == "孕婦":
        message = "站在使用者背後呈弓箭步，前腳放在使用者雙腳間，一手握住另一手拳頭，置於胸骨下半部，雙手往內、往上施力五次，反覆動作直到使用者咳出異物。"
    elif user_type == "獨居":
        message = "請找到穩固的桌子或椅子，頂住肚臍與劍突的中間處用力推。"

    send_line_message(user_id, f"⚠️偵測到噎到！請盡快救援或撥打119求救!\n\n使用者類型：{user_type}\n建議操作：{message}")
    play_audio(message)
# 模型及偵測部分--------------------------------------
def load_teachable_machine_model(model_path):
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()

    with open("labels.txt", "r") as label_file:
        class_names = [line.strip() for line in label_file.readlines()]

    return interpreter, class_names

def preprocess_frame(frame, input_resolution):
    frame_resized = cv2.resize(frame, (input_resolution, input_resolution))
    frame_normalized = frame_resized / 255.0
    return np.expand_dims(frame_normalized, axis=0).astype(np.float32)

def predict_pose(interpreter, frame, input_resolution, class_names):
    processed_frame = preprocess_frame(frame, input_resolution)

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    interpreter.set_tensor(input_details[0]['index'], processed_frame)
    interpreter.invoke()

    output_data = interpreter.get_tensor(output_details[0]['index'])
    predicted_class = class_names[np.argmax(output_data)]
    return predicted_class

def detect_choking(interpreter, frame, input_resolution, class_names):
    predicted_class = predict_pose(interpreter, frame, input_resolution, class_names)
    # print(predicted_class)
    if predicted_class == "1 choke":
        return 1
    return 0
# 模型及偵測部分--------------------------------------
def main():
    user_type = get_user_type()

    model_path = "model_unquant.tflite"
    interpreter, class_names = load_teachable_machine_model(model_path)
    input_resolution = 224

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("無法啟動攝像頭")
        return
    print("開始監測噎到狀態，按下'q'結束監測")
    i = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("無法讀取影像")
                break
            
            cv2.imshow("Webcam Feed", frame)

            if detect_choking(interpreter, frame, input_resolution, class_names) == 1:
                i += 1
                # print(i)
                if i == 25:
                    choking_alert(user_type)
            else:
                i = 0 # 中間出現為 normal 則歸 0 重新計算

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("退出程式")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        GPIO.cleanup()

@app.route("/callback", methods=['POST'])
def callback():
    signature = request.headers['X-Line-Signature']
    body = request.get_data(as_text=True)

    try:
        handler.handle(body, signature)
    except InvalidSignatureError:
        abort(400)
    return 'OK'

@handler.add(MessageEvent, message=TextMessageContent)
def message_text(event):
    received_text = event.message.text
    reply_token = event.reply_token

    if received_text == "開始使用":
        send_start_prompt(reply_token)
    else:
        with ApiClient(configuration) as api_client:
            line_bot_api = MessagingApi(api_client)
            line_bot_api.reply_message_with_http_info(
                ReplyMessageRequest(
                    reply_token=reply_token,
                    messages=[TextMessage(text="請輸入\"開始使用\"來啟動系統。")]
                )
            )

@handler.add(PostbackEvent)
def handle_postback(event):
    postback_data = event.postback.data

    if postback_data == "start_yes":
        send_line_message(user_id, "系統啟動成功！請於螢幕輸入個人設定。")
        main()
    elif postback_data == "start_no":
        send_line_message(user_id, "已取消啟動YeCare。")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001)