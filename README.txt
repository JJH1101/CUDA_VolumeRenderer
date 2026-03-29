0. Build
	1) root directory로 이동
	2) cmd에 "cmake -B build" 입력
	3) 'root/build' directory에 solution 파일 생성

1. Usage
	- 카메라 이동: 마우스 휠 버튼 클릭 후 마우스 조작
	- 카메라 회전: 마우스 왼쪽 버튼 클릭 후 마우스 조작
	- 카메라 줌인/줌아웃: 마우스 휠을 위/아래로 조작
	- '+', '-' : density 조작
	- ']', '[': brightness 조작
	- '1': material 0 on/off
	- '2': material 1 on/off
	- ';', ''': transfer function offset 조작
	- '.', ',': transfer function scale 조작
	- parameter 조절 방식은 프로그램 실행 시 콘솔에도 출력됩니다.

2. Directory
	- bin: dll 파일 위치
	- Common: CUDA helper 및 3rd party 라이브러리 위치
	- shaders: vertex, fragment shader 및 shader load 함수 위치
	- src: 소스 파일 위치
	- volumeData: 볼륨 데이터 den 파일 및 configuration JSON 파일 위치

3. Reference
	- https://github.com/NVIDIA/cuda-samples/tree/master/Samples/5_Domain_Specific/volumeRender
	

