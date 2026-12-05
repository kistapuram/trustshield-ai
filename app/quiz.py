"""Questions for the scam-spotting quiz."""

QUESTIONS = [
    {"text": "Your SBI KYC has expired. Account will be blocked today. Update at http://sbi-kyc-update.xyz",
     "scam": True, "why": "Pressure, a threat and a look-alike website. Banks do not ask you to update KYC through such links."},
    {"text": "482913 is your OTP for a payment of Rs.799. Do not share this OTP with anyone. -Your Bank",
     "scam": False, "why": "A normal OTP message. It becomes dangerous only if someone asks you to read it out."},
    {"text": "A buyer says: 'I have sent you Rs.5,000. Just enter your UPI PIN to receive it.'",
     "scam": True, "why": "Receiving money never needs your PIN. Entering it sends money away."},
    {"text": "A shop's QR code shows the shop's name and asks you to type the amount yourself.",
     "scam": False, "why": "This is how most genuine shop QR codes work. Still check the name before paying."},
    {"text": "Congratulations! You won Rs.25 lakh in a lucky draw. Pay Rs.2,500 processing fee to claim.",
     "scam": True, "why": "You cannot win a draw you never entered, and real prizes do not ask for a fee."},
    {"text": "A caller from 'bank support' asks you to install a screen-sharing app to fix your account.",
     "scam": True, "why": "Screen sharing lets them see your OTPs and PIN. Hang up and call your bank yourself."},
    {"text": "Rs.340 debited from A/c XX4417 to a food delivery app, just after you ordered. No links.",
     "scam": False, "why": "A routine alert matching something you did, with nothing asking you to act."},
    {"text": "'I sent money to your number by mistake. Please return it urgently, my mother is in hospital.'",
     "scam": True, "why": "A common emotional trick. Check your real bank statement, and let your bank handle any wrong transfer."},
]
