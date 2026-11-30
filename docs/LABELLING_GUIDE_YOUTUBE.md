# Labelling guide: Hindi YouTube comments (human labelling, single annotator)

Used for `data/youtube/labelling/label_sumukh.xlsx` (its "READ FIRST" sheet is this text). The examples are short
illustrative sentences written for this guide, not comments from the dataset.

## The question

Stance is ONLY toward the claim **"Climate change and global warming is a serious concern."**
Would the writer agree with it? Yes = **Favour**. No = **Against**. Cannot tell = **None**.

## Rules (2 examples each)

1. **Favour**: treats warming or its effects as real and worrying (heat, floods, glaciers, "we must act"), even
   without the words "climate change".
   * "इस बार गर्मी ने सारे रिकॉर्ड तोड़ दिए, अभी नहीं संभले तो बच्चों का क्या होगा" -> Favour
   * "glacier pighal rahe hain bhai, ab to kuch karna hi padega" -> Favour

2. **Against**: denies, dismisses or mocks it ("natural cycle", "God's will", "media hype", "scam/agenda/propaganda",
   "so cold, where is global warming?", "action is useless").
   * "ये सब प्राकृतिक चक्र है, पहले भी ऐसा होता था, बस मीडिया का हाइप है" -> Against
   * "itni thand pad rahi hai, kahan hai global warming? sab agenda hai" -> Against

3. **None**: off-topic, questions, neutral facts, undecided.
   * "ye video kis camera se shoot kiya hai?" -> None
   * "बादल फटना क्या होता है, कोई समझाएगा?" -> None

4. **Blaming the West** ("you caused it, you pay") accepts that it is real -> **Favour**; **None** if it says nothing
   about it being a problem.
   * "अमेरिका और यूरोप ने धरती गर्म की है, अब भरपाई भी वही करें" -> Favour
   * "western countries hamesha bharat ko gyaan dete rehte hain" -> None

5. **Attacking activists** (e.g. Greta) -> **Against** only if it dismisses the concern itself; insulting a person with
   no view on the issue -> **None**.
   * "Greta ka drama band karo, climate crisis naam ki koi cheez nahi hai" -> Against
   * "ग्रेटा बहुत घमंडी लगती है, उसकी बातें सुनने का मन नहीं करता" -> None

6. **Pollution-only** comments (Diwali crackers, smog) with no link to climate, warming or weather -> **None**,
   including "pollution is exaggerated to target festivals".
   * "दिवाली पर पटाखों से इतना धुआँ है कि साँस लेना मुश्किल हो गया" -> None
   * "pollution ka bahana bana ke sirf hamare tyohar target karte hain" -> None

7. **Sarcasm**: label what the writer MEANS, and mark **sarcastic = yes** (otherwise sarcastic = no).
   * "वाह, पेड़ काटते रहो, बढ़िया भविष्य बना रहे हो 👏" -> Favour, sarcastic yes
   * "haan haan, December me razai odh ke global warming mana rahe hain 😂" -> Against, sarcastic yes

8. **English-only, spam or unreadable** -> **Discard** (Hindi in Devanagari, in Latin letters or mixed with English is
   fine).
   * "Great video, very informative" -> Discard
   * "subscribe to my channel for daily shorts 🔥🔥" -> Discard

## How to fill the workbook

* Sheet **label**: for every row pick `stance` (Favour / Against / None / Discard) and `sarcastic` (yes / no) from the
  drop-downs. Fill both, also for Discard rows (sarcastic = no).
* Sheet **reserve**: label reserve rows only to replace Discard rows, until you have 500 usable comments in total.
* Do not edit `row_id` or `text`. Label each row on its own; do not scroll back to compare.
