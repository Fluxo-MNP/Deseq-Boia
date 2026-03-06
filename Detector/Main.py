import cv2
import mediapipe as mp
import time

# Configurações do Mediapipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# Datasets de índices dos landmarks do Mediapipe
TIP_IDS = [4, 8, 12, 16, 20]  # polegar, indicador, médio, anelar, mínimo
PIP_IDS = [3, 6, 10, 14, 18]

def count_fingers(hand_landmarks, hand_label):
    """
    Conta quantos dedos estão levantados usando os landmarks do Mediapipe.
    hand_landmarks: lista de landmarks normalizados (x,y,z)
    hand_label: 'Left' ou 'Right' (string)
    Retorna inteiro com quantidade de dedos levantados (0..5)
    """
    fingers = []

    # Polegar: compara posição x do tip com o ip (ou mcp) dependendo da mão
    thumb_tip_x = hand_landmarks[TIP_IDS[0]].x
    thumb_ip_x = hand_landmarks[PIP_IDS[0]].x
    if hand_label == "Right":
        fingers.append(1 if thumb_tip_x < thumb_ip_x else 0)
    else:
        fingers.append(1 if thumb_tip_x > thumb_ip_x else 0)

    # Outros 4 dedos: compara y do tip com y do PIP (se tip está acima -> dedo estendido)
    for i in range(1, 5):
        tip_y = hand_landmarks[TIP_IDS[i]].y
        pip_y = hand_landmarks[PIP_IDS[i]].y
        fingers.append(1 if tip_y < pip_y else 0)

    return sum(fingers)

def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # usa DirectShow no Windows
    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    ) as hands:
        prev_time = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Espelhar o frame para comportamento mais natural (opcional)
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            # Converter BGR -> RGB e processar
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            count = 0
            if results.multi_hand_landmarks and results.multi_handedness:
                # Itera cada mão detectada
                for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                    label = handedness.classification[0].label  # 'Left' ou 'Right'
                    # Desenhar landmarks
                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                    # Contar dedos da mão atual
                    fingers_up = count_fingers(hand_landmarks.landmark, label)
                    # Opcional: mostrar contador por mão perto do pulso
                    wrist = hand_landmarks.landmark[0]
                    cx, cy = int(wrist.x * w), int(wrist.y * h)
                    cv2.putText(frame, f'{label}: {fingers_up}', (cx - 40, cy - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)

                    # Para simplificar, apenas some as mãos detectadas
                    count += fingers_up

            # Mostrar contador total na tela
            cv2.rectangle(frame, (10, 10), (160, 80), (0, 0, 0), -1)
            cv2.putText(frame, 'Dedos:', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(frame, str(count), (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 0), 4)

            # FPS
            cur_time = time.time()
            fps = 1 / (cur_time - prev_time) if prev_time else 0
            prev_time = cur_time
            cv2.putText(frame, f'FPS: {int(fps)}', (w - 120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.imshow('Contador de Dedos', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):  # Esc ou q para sair
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()