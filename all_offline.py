from offline_date import predict_date_from_cheque
from offline_amount import predict_amount_from_cheque
from all_account import extract_account_number
from offline_amount import  predict_amount_from_cheque

cheque_image="test20.tif"

date_result = predict_date_from_cheque(cheque_image)
amount_result= predict_amount_from_cheque(cheque_image)
account_result= extract_account_number(cheque_image)
print("Predicted Date:", date_result)
print("Predicted amount:", amount_result)
print("Predicted account:", account_result)
