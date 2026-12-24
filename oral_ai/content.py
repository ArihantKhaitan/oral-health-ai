"""All user-facing text: interface strings and condition information, in English and Hindi."""

TRANSLATIONS = {
    'en': {
        'app_title': 'Oral Health AI',
        'page_title': 'Oral Health AI: check a mouth sore, patch or tooth with a photo',
        'skip': 'Skip to the photo check',
        'nav_check': 'Check a photo',
        'nav_conditions': 'Conditions',
        'nav_accuracy': 'Accuracy',
        'language': 'Language',

        'hero_title': 'Worried about something in your mouth? Take a photo.',
        'hero_text': 'Get a first check for ten conditions, including mouth cancer and the early changes caused by tobacco, gutkha and supari. Free, in English and Hindi.',
        'take_photo': 'Take a photo',
        'choose_photo': 'Choose a photo',
        'capture': 'Capture',
        'cancel': 'Cancel',
        'camera_starting': 'Starting the camera. Allow access if your browser asks.',
        'camera_ready': 'Hold your mouth close to the camera, then press Capture.',
        'camera_blocked': 'The camera is blocked. Allow it from the icon beside the web address, or choose a photo instead.',
        'camera_missing': 'No camera is available. Choose a photo instead.',
        'drop_hint': 'or drop a photo here',
        'try_another': 'Check another photo',
        'privacy': 'Your photo is checked and then discarded. It is not saved.',
        'not_diagnosis': 'This is a first check, not a diagnosis.',
        'photo_tips_title': 'How to get a clear photo',
        'photo_tips': ['Stand in daylight or use the flash.', 'Get close, so the sore, patch or tooth fills the frame.', 'Tap the screen to focus, then hold still.'],
        'checking': 'Checking your photo',
        'your_photo': 'Your photo',
        'show_heat': 'Show where the AI looked',
        'heat_help': 'Red areas counted most towards the answer. Blue areas did not count.',

        'bad_image': 'This file did not open as a photo. Choose a JPG, PNG or WEBP file.',
        'too_large': 'This photo is over 15 MB. Choose a smaller one.',
        'analysis_failed': 'The check did not finish. Check your connection and try again.',
        'model_missing': 'Photo checks are not available right now. Please try again later.',
        'quality_small': 'The photo is very small.',
        'quality_dark': 'The photo is too dark.',
        'quality_bright': 'The photo is too bright.',
        'quality_blur': 'The photo looks blurry.',
        'quality_retake': 'The answer may be wrong. Take a clearer photo if you can.',

        'result_title': 'Result',
        'closest_match': 'The closest match is',
        'match_strength': 'Match',
        'what_to_do': 'What to do',
        'unsure_title': 'No clear answer',
        'unsure_msg': 'The photo could match more than one condition. Try again closer and in better light. If something in your mouth worries you, show it to a dentist.',
        'not_mouth_title': 'This does not look like a mouth',
        'not_mouth_msg': 'Choose a close photo of the inside of your mouth, your teeth or your lips.',
        'suspicious_title': 'Similarity to cancer or pre-cancer',
        'suspicious_flag': 'This is above the alert level. Show it to a dentist or doctor this week, even if another condition is named above.',
        'suspicious_ok': 'This is below the alert level. It does not rule out cancer.',
        'alert_level': 'Alert level',
        'all_scores': 'All conditions compared',
        'signs_shown': 'Typical signs',
        'causes_title': 'Common causes',
        'treatment_title': 'How it is treated',
        'find_dentist': 'Find a dentist near you',
        'download_report': 'Download report for your dentist',

        'questions_title': 'Two questions a dentist would ask',
        'questions_text': 'Your answers are added to the report. They do not change the photo result.',
        'warn_title': 'Have you noticed any of these?',
        'warn_sore': 'A sore or ulcer that has not healed in two weeks',
        'warn_patch': 'A white or red patch that does not rub off',
        'warn_lump': 'A lump or thick area in the mouth, cheek or neck',
        'warn_bleed': 'Bleeding or numbness with no clear reason',
        'warn_open': 'The mouth not opening fully, or burning with spicy food',
        'warn_swallow': 'Pain or difficulty swallowing',
        'warn_msg': 'See a dentist or doctor this week, whatever the photo result says. These signs need to be looked at in person.',
        'risk_title': 'Do you use any of these?',
        'risk_tobacco': 'Chewing tobacco, gutkha or khaini',
        'risk_paan': 'Paan, supari or pan masala',
        'risk_smoke': 'Cigarettes, bidi or hookah',
        'risk_alcohol': 'Alcohol, regularly',
        'risk_msg_one': 'This raises the risk of mouth cancer. Have your mouth checked by a dentist once a year.',
        'risk_msg_many': 'Together these raise the risk of mouth cancer much more than one alone. Have your mouth checked by a dentist every six months.',
        'quit_line': 'To stop tobacco, call the free National Tobacco Quitline on 1800-11-2356.',

        'conditions_title': 'What it checks for',
        'conditions_text': 'Grouped by how soon to see someone.',
        'group_high': 'See someone this week',
        'group_medium': 'See a dentist within two weeks',
        'group_low': 'Mention at your next dental visit',

        'accuracy_title': 'How often it is right',
        'accuracy_text': 'Measured on {photos} mouth photos the AI had never seen, with copies removed.',
        'acc_caught': 'Out of 100 photos of cancer or pre-cancer, it raises an alert for {n}.',
        'acc_false': 'Out of 100 other mouth photos, it raises a false alert for {n}.',
        'acc_exact': 'Out of 100 photos, it names the exact condition for {n}.',
        'acc_table': 'Exact condition named correctly, by condition',
        'acc_condition': 'Condition',
        'acc_right': 'Correct',
        'acc_photos': 'Photos tested',
        'limits_title': 'Where it falls short',
        'limits': ['It has been tested on photo collections, not on patients in a clinic.', 'Most harmless lesions raise an alert too. Only an examination can tell them apart.', 'It is often wrong about teeth with fillings, crowns or braces, or several problems at once.', 'It has not been tested separately on Indian patients.', 'A photo shows only the surface. Early cancer can be invisible.'],

        'disclaimer_text': 'Oral Health AI is a screening aid and does not replace an examination by a dentist or doctor. It misses some cancers and raises some false alarms.',
        'made_by': 'Made by Arihant Khaitan',
        'source_code': 'Source code',
        'report_bug': 'Report a problem',

        'report_title': 'Mouth photo check',
        'report_date': 'Date',
        'report_scores': 'Closest matches',
        'report_risk': 'Habits reported',
        'report_warn': 'Signs reported',
        'report_none': 'None reported',
        'heatmap_image': 'Where the AI looked',

        'disease_Oral_Cancer': 'Mouth cancer',
        'disease_Leukoplakia': 'Leukoplakia',
        'disease_Lichen_Planus': 'Oral lichen planus',
        'disease_Submucous_Fibrosis': 'Oral submucous fibrosis',
        'disease_Ulcers': 'Mouth ulcer',
        'disease_Gingivitis': 'Gingivitis',
        'disease_Caries': 'Tooth decay',
        'disease_Calculus': 'Tartar',
        'disease_Tooth Discoloration': 'Tooth discoloration',
        'disease_Hypodontia': 'Missing teeth',
        'disease_Normal_Mouth': 'Healthy mouth',
        'disease_Not_A_Mouth': 'Not a mouth photo',
    },
    'hi': {
        'app_title': 'Oral Health AI',
        'page_title': 'Oral Health AI: फोटो से मुंह के घाव, धब्बे या दांत की जांच',
        'skip': 'सीधे फोटो जांच पर जाएं',
        'nav_check': 'फोटो जांचें',
        'nav_conditions': 'बीमारियां',
        'nav_accuracy': 'सटीकता',
        'language': 'भाषा',

        'hero_title': 'मुंह में कुछ ठीक नहीं लग रहा? एक फोटो लें।',
        'hero_text': 'दस स्थितियों की शुरुआती जांच पाएं, जिनमें मुंह का कैंसर और तंबाकू, गुटखा व सुपारी से होने वाले शुरुआती बदलाव शामिल हैं। मुफ़्त, हिंदी और अंग्रेज़ी में।',
        'take_photo': 'फोटो लें',
        'choose_photo': 'फोटो चुनें',
        'capture': 'फोटो खींचें',
        'cancel': 'रद्द करें',
        'camera_starting': 'कैमरा चालू हो रहा है। ब्राउज़र पूछे तो अनुमति दें।',
        'camera_ready': 'मुंह को कैमरे के पास लाएं, फिर फोटो खींचें।',
        'camera_blocked': 'कैमरा बंद है। वेब पते के पास वाले आइकन से अनुमति दें, या फोटो चुनें।',
        'camera_missing': 'कैमरा नहीं मिला। इसकी जगह फोटो चुनें।',
        'drop_hint': 'या फोटो यहां छोड़ें',
        'try_another': 'दूसरी फोटो जांचें',
        'privacy': 'फोटो जांच के बाद हटा दी जाती है। इसे सेव नहीं किया जाता।',
        'not_diagnosis': 'यह शुरुआती जांच है, निदान नहीं।',
        'photo_tips_title': 'साफ़ फोटो कैसे लें',
        'photo_tips': ['दिन की रोशनी में खड़े हों या फ्लैश चालू करें।', 'पास से लें, ताकि घाव, धब्बा या दांत फ्रेम में पूरा दिखे।', 'फोकस के लिए स्क्रीन पर टैप करें, फिर फोन स्थिर रखें।'],
        'checking': 'फोटो की जांच हो रही है',
        'your_photo': 'आपकी फोटो',
        'show_heat': 'दिखाएं कि AI ने कहां देखा',
        'heat_help': 'लाल हिस्सों का उत्तर पर सबसे ज़्यादा असर पड़ा। नीले हिस्सों का नहीं।',

        'bad_image': 'यह फ़ाइल फोटो के रूप में नहीं खुली। JPG, PNG या WEBP फ़ाइल चुनें।',
        'too_large': 'यह फोटो 15 MB से बड़ी है। छोटी फोटो चुनें।',
        'analysis_failed': 'जांच पूरी नहीं हुई। इंटरनेट देखें और फिर कोशिश करें।',
        'model_missing': 'अभी फोटो की जांच उपलब्ध नहीं है। थोड़ी देर बाद कोशिश करें।',
        'quality_small': 'फोटो बहुत छोटी है।',
        'quality_dark': 'फोटो में रोशनी बहुत कम है।',
        'quality_bright': 'फोटो में रोशनी बहुत ज़्यादा है।',
        'quality_blur': 'फोटो धुंधली लगती है।',
        'quality_retake': 'उत्तर गलत हो सकता है। हो सके तो साफ़ फोटो लें।',

        'result_title': 'परिणाम',
        'closest_match': 'सबसे ज़्यादा मेल',
        'match_strength': 'मेल',
        'what_to_do': 'क्या करें',
        'unsure_title': 'साफ़ उत्तर नहीं मिला',
        'unsure_msg': 'यह फोटो एक से ज़्यादा स्थितियों से मेल खाती है। और पास से, अच्छी रोशनी में फिर कोशिश करें। मुंह में कुछ चिंता की बात लगे तो दंत चिकित्सक को दिखाएं।',
        'not_mouth_title': 'यह मुंह की फोटो नहीं लगती',
        'not_mouth_msg': 'मुंह के अंदर, दांतों या होंठों की पास से ली गई फोटो चुनें।',
        'suspicious_title': 'कैंसर या कैंसर से पहले की स्थिति से समानता',
        'suspicious_flag': 'यह चेतावनी स्तर से ऊपर है। ऊपर कोई दूसरी स्थिति लिखी हो तब भी इसी सप्ताह दंत चिकित्सक या डॉक्टर को दिखाएं।',
        'suspicious_ok': 'यह चेतावनी स्तर से नीचे है। इससे कैंसर की संभावना खत्म नहीं होती।',
        'alert_level': 'चेतावनी स्तर',
        'all_scores': 'सभी स्थितियों की तुलना',
        'signs_shown': 'सामान्य लक्षण',
        'causes_title': 'सामान्य कारण',
        'treatment_title': 'इलाज कैसे होता है',
        'find_dentist': 'अपने पास दंत चिकित्सक खोजें',
        'download_report': 'दंत चिकित्सक के लिए रिपोर्ट डाउनलोड करें',

        'questions_title': 'दो सवाल जो दंत चिकित्सक पूछेंगे',
        'questions_text': 'आपके जवाब रिपोर्ट में जुड़ जाते हैं। इनसे फोटो का परिणाम नहीं बदलता।',
        'warn_title': 'क्या आपने इनमें से कुछ देखा है?',
        'warn_sore': 'घाव या छाला जो दो सप्ताह में ठीक नहीं हुआ',
        'warn_patch': 'सफेद या लाल धब्बा जो रगड़ने से नहीं हटता',
        'warn_lump': 'मुंह, गाल या गर्दन में गांठ या मोटापन',
        'warn_bleed': 'बिना किसी साफ़ कारण के खून आना या सुन्नपन',
        'warn_open': 'मुंह पूरा न खुलना, या मसालेदार खाने से जलन',
        'warn_swallow': 'निगलने में दर्द या कठिनाई',
        'warn_msg': 'फोटो का परिणाम कुछ भी हो, इसी सप्ताह दंत चिकित्सक या डॉक्टर से मिलें। इन लक्षणों की सामने से जांच जरूरी है।',
        'risk_title': 'क्या आप इनमें से कुछ लेते हैं?',
        'risk_tobacco': 'चबाने वाला तंबाकू, गुटखा या खैनी',
        'risk_paan': 'पान, सुपारी या पान मसाला',
        'risk_smoke': 'सिगरेट, बीड़ी या हुक्का',
        'risk_alcohol': 'नियमित रूप से शराब',
        'risk_msg_one': 'इससे मुंह के कैंसर का खतरा बढ़ता है। साल में एक बार दंत चिकित्सक से मुंह की जांच करवाएं।',
        'risk_msg_many': 'इन्हें साथ लेने से मुंह के कैंसर का खतरा और भी ज़्यादा बढ़ता है। हर छह महीने में दंत चिकित्सक से मुंह की जांच करवाएं।',
        'quit_line': 'तंबाकू छोड़ने के लिए राष्ट्रीय तंबाकू क्विटलाइन 1800-11-2356 पर मुफ़्त कॉल करें।',

        'conditions_title': 'यह किन स्थितियों की जांच करता है',
        'conditions_text': 'डॉक्टर को कितनी जल्दी दिखाना है, उस हिसाब से।',
        'group_high': 'इसी सप्ताह दिखाएं',
        'group_medium': 'दो सप्ताह में दंत चिकित्सक को दिखाएं',
        'group_low': 'दंत चिकित्सक के अगले दौरे पर बताएं',

        'accuracy_title': 'यह कितनी बार सही होता है',
        'accuracy_text': 'मुंह की {photos} फोटो पर मापा गया, जिन्हें AI ने पहले कभी नहीं देखा था। एक जैसी फोटो हटा दी गई थीं।',
        'acc_caught': 'कैंसर या कैंसर से पहले की 100 फोटो में से यह {n} पर चेतावनी देता है।',
        'acc_false': 'मुंह की 100 दूसरी फोटो में से यह {n} पर गलत चेतावनी देता है।',
        'acc_exact': '100 फोटो में से यह {n} में सही स्थिति का नाम बताता है।',
        'acc_table': 'हर स्थिति में सही नाम बताने की दर',
        'acc_condition': 'स्थिति',
        'acc_right': 'सही',
        'acc_photos': 'जांची गई फोटो',
        'limits_title': 'इसकी सीमाएं',
        'limits': ['इसे फोटो संग्रहों पर जांचा गया है, क्लिनिक में मरीजों पर नहीं।', 'ज़्यादातर साधारण घावों पर भी चेतावनी आ जाती है। फर्क केवल डॉक्टर की जांच से पता चलता है।', 'फिलिंग, क्राउन या ब्रेसेस वाले दांतों पर, या कई समस्याएं एक साथ होने पर, यह अक्सर गलत होता है।', 'इसे भारतीय मरीजों पर अलग से नहीं जांचा गया है।', 'फोटो में केवल ऊपरी सतह दिखती है। शुरुआती कैंसर दिखाई न दे, ऐसा हो सकता है।'],

        'disclaimer_text': 'Oral Health AI शुरुआती जांच में मदद करता है। यह दंत चिकित्सक या डॉक्टर की जांच की जगह नहीं ले सकता। यह कुछ कैंसर छोड़ सकता है और कुछ गलत चेतावनियां दे सकता है।',
        'made_by': 'Arihant Khaitan द्वारा बनाया गया',
        'source_code': 'सोर्स कोड',
        'report_bug': 'समस्या बताएं',

        'report_title': 'मुंह की फोटो जांच',
        'report_date': 'तारीख',
        'report_scores': 'सबसे ज़्यादा मेल',
        'report_risk': 'बताई गई आदतें',
        'report_warn': 'बताए गए लक्षण',
        'report_none': 'कोई नहीं',
        'heatmap_image': 'AI ने कहां देखा',

        'disease_Oral_Cancer': 'मुंह का कैंसर',
        'disease_Leukoplakia': 'ल्यूकोप्लाकिया',
        'disease_Lichen_Planus': 'ओरल लाइकेन प्लेनस',
        'disease_Submucous_Fibrosis': 'ओरल सबम्यूकस फाइब्रोसिस',
        'disease_Ulcers': 'मुंह का छाला',
        'disease_Gingivitis': 'मसूड़ों की सूजन',
        'disease_Caries': 'दांतों की सड़न',
        'disease_Calculus': 'टार्टर',
        'disease_Tooth Discoloration': 'दांतों का रंग बदलना',
        'disease_Hypodontia': 'गायब दांत',
        'disease_Normal_Mouth': 'स्वस्थ मुंह',
        'disease_Not_A_Mouth': 'मुंह की फोटो नहीं',
    },
}


DISEASE_DATABASE = {
    'Oral_Cancer': {
        'en': {
            'risk_level': 'high',
            'description': 'Oral cancer is a serious condition where malignant cells form in the tissues of the mouth or throat. Early detection significantly improves survival rates.',
            'symptoms': [
                'Persistent mouth sores that don\'t heal (>2 weeks)',
                'White or red patches inside mouth',
                'Lump or thickening in cheek or neck',
                'Difficulty swallowing or chewing',
                'Numbness in tongue, lip, or mouth',
                'Unexplained bleeding in mouth',
                'Chronic sore throat or hoarseness',
                'Jaw pain or stiffness'
            ],
            'causes': [
                'Tobacco use (smoking, chewing, gutka)',
                'Heavy alcohol consumption',
                'Human papillomavirus (HPV) infection',
                'Excessive sun exposure (lip cancer)',
                'Poor nutrition and diet',
                'Weakened immune system',
                'Family history of cancer',
                'Chronic irritation from rough teeth'
            ],
            'treatments': [
                'Surgical removal of tumor',
                'Radiation therapy',
                'Chemotherapy',
                'Targeted drug therapy',
                'Immunotherapy',
                'Reconstructive surgery',
                'Speech and swallowing therapy',
                'Regular follow-up monitoring'
            ],
            'urgency': 'Urgent - See a dentist, ENT doctor or oral surgeon within the next few days. Only an examination and biopsy can confirm or rule out cancer.'
        },
        'hi': {
            'risk_level': 'high',
            'description': 'मुंह का कैंसर एक गंभीर स्थिति है जहां मुंह या गले के ऊतकों में घातक कोशिकाएं बनती हैं। जल्दी पता लगाने से जीवित रहने की दर में काफी सुधार होता है।',
            'symptoms': [
                'मुंह में न भरने वाले घाव (>2 सप्ताह)',
                'मुंह के अंदर सफेद या लाल धब्बे',
                'गाल या गर्दन में गांठ',
                'निगलने या चबाने में कठिनाई',
                'जीभ या होंठ में सुन्नता',
                'मुंह में अस्पष्ट रक्तस्राव',
                'लंबे समय तक गले में खराश',
                'जबड़े में दर्द या अकड़न'
            ],
            'causes': [
                'तंबाकू का उपयोग (धूम्रपान, चबाना, गुटखा)',
                'अत्यधिक शराब का सेवन',
                'HPV संक्रमण',
                'अत्यधिक धूप',
                'खराब पोषण',
                'कमजोर प्रतिरक्षा प्रणाली',
                'कैंसर का पारिवारिक इतिहास',
                'खुरदरे दांतों से पुरानी जलन'
            ],
            'treatments': [
                'ट्यूमर को शल्य चिकित्सा से हटाना',
                'विकिरण चिकित्सा',
                'कीमोथेरेपी',
                'लक्षित दवा चिकित्सा',
                'इम्यूनोथेरेपी',
                'पुनर्निर्माण सर्जरी',
                'भाषण और निगलने की थेरेपी',
                'नियमित अनुवर्ती निगरानी'
            ],
            'urgency': 'जरूरी - अगले कुछ दिनों में दंत चिकित्सक, ENT डॉक्टर या ओरल सर्जन से मिलें। केवल जांच और बायोप्सी से ही कैंसर की पुष्टि हो सकती है।'
        }
    },
    
    'Leukoplakia': {
        'en': {
            'risk_level': 'high',
            'description': 'Leukoplakia is a white patch in the mouth that cannot be rubbed off and has no other explanation. Most patches never become cancer, but some do, so every one needs to be examined.',
            'symptoms': ['White or grey patch that does not wipe away', 'Patch may be flat, thick or rough', 'Usually on the cheek, gum, tongue or floor of the mouth', 'Often painless', 'Red areas within the patch are a more serious sign'],
            'causes': ['Chewing or smoking tobacco', 'Paan, gutkha and areca nut (supari)', 'Heavy alcohol use', 'Constant rubbing from a sharp tooth or denture'],
            'treatments': ['Stop all tobacco, gutkha and supari', 'Biopsy to check for early cell changes', 'Removal of the patch if changes are found', 'Smoothing sharp teeth or fixing dentures', 'Regular follow-up, even after it clears'],
            'urgency': 'See a dentist or oral medicine specialist this week. Ask whether a biopsy is needed.'
        },
        'hi': {
            'risk_level': 'high',
            'description': 'ल्यूकोप्लाकिया मुंह में ऐसा सफेद धब्बा है जो रगड़ने से नहीं हटता और जिसका कोई और कारण नहीं मिलता। ज़्यादातर धब्बे कैंसर नहीं बनते, लेकिन कुछ बन सकते हैं, इसलिए हर धब्बे की जांच जरूरी है।',
            'symptoms': ['सफेद या भूरा धब्बा जो पोंछने से नहीं हटता', 'धब्बा सपाट, मोटा या खुरदरा हो सकता है', 'अक्सर गाल, मसूड़े, जीभ या जीभ के नीचे', 'अक्सर दर्द नहीं होता', 'धब्बे में लाल हिस्सा ज़्यादा गंभीर संकेत है'],
            'causes': ['तंबाकू चबाना या धूम्रपान', 'पान, गुटखा और सुपारी', 'अत्यधिक शराब', 'नुकीले दांत या डेन्चर की लगातार रगड़'],
            'treatments': ['तंबाकू, गुटखा और सुपारी पूरी तरह बंद करें', 'शुरुआती बदलाव देखने के लिए बायोप्सी', 'बदलाव मिलने पर धब्बा हटाना', 'नुकीले दांत या डेन्चर ठीक करवाना', 'ठीक होने के बाद भी नियमित जांच'],
            'urgency': 'इसी सप्ताह दंत चिकित्सक या ओरल मेडिसिन विशेषज्ञ से मिलें। पूछें कि बायोप्सी की जरूरत है या नहीं।'
        }
    },

    'Lichen_Planus': {
        'en': {
            'risk_level': 'medium',
            'description': 'Oral lichen planus is a long-term inflammation of the mouth lining caused by the immune system. It is not contagious. A small number of cases turn into cancer over many years, so it needs regular checks.',
            'symptoms': ['Lacy white lines, often on both cheeks', 'Red, swollen or sore areas', 'Burning with hot, sour or spicy food', 'Open sores in more severe cases', 'Tender, peeling gums'],
            'causes': ['Immune system reaction, exact cause unknown', 'Reaction to some medicines', 'Reaction to some dental filling materials', 'Linked with hepatitis C in some people'],
            'treatments': ['Steroid gel or mouthwash prescribed by a doctor', 'Avoiding spicy, sour and very hot food', 'Avoiding tobacco and alcohol', 'Biopsy to confirm the diagnosis', 'Check-up at least once a year'],
            'urgency': 'See a dentist or oral medicine specialist within 1-2 weeks, sooner if there are open sores.'
        },
        'hi': {
            'risk_level': 'medium',
            'description': 'ओरल लाइकेन प्लेनस मुंह की परत की लंबे समय तक रहने वाली सूजन है, जो प्रतिरक्षा प्रणाली के कारण होती है। यह फैलने वाली बीमारी नहीं है। कई वर्षों में कुछ मामलों में कैंसर बन सकता है, इसलिए नियमित जांच जरूरी है।',
            'symptoms': ['जाली जैसी सफेद लकीरें, अक्सर दोनों गालों पर', 'लाल, सूजे या दर्द वाले हिस्से', 'गर्म, खट्टे या मसालेदार खाने से जलन', 'गंभीर मामलों में खुले घाव', 'मसूड़ों में दर्द और परत उतरना'],
            'causes': ['प्रतिरक्षा प्रणाली की प्रतिक्रिया, सही कारण अज्ञात', 'कुछ दवाओं की प्रतिक्रिया', 'दांत भरने की कुछ सामग्री की प्रतिक्रिया', 'कुछ लोगों में हेपेटाइटिस C से संबंध'],
            'treatments': ['डॉक्टर द्वारा दिया गया स्टेरॉयड जेल या माउथवॉश', 'मसालेदार, खट्टे और बहुत गर्म खाने से बचें', 'तंबाकू और शराब से बचें', 'पुष्टि के लिए बायोप्सी', 'साल में कम से कम एक बार जांच'],
            'urgency': '1-2 सप्ताह में दंत चिकित्सक या ओरल मेडिसिन विशेषज्ञ से मिलें। खुले घाव हों तो और जल्दी मिलें।'
        }
    },

    'Submucous_Fibrosis': {
        'en': {
            'risk_level': 'high',
            'description': 'Oral submucous fibrosis (OSMF) makes the lining of the mouth stiff and pale, so the mouth opens less and less. It is strongly linked to supari and gutkha, and it can turn into cancer.',
            'symptoms': ['Mouth does not open as wide as before', 'Burning with spicy food', 'Pale, white or marbled lining of the cheeks', 'Tight bands felt inside the cheeks', 'Stiff tongue, or trouble whistling or blowing'],
            'causes': ['Areca nut (supari) in any form', 'Gutkha and pan masala', 'Paan, with or without tobacco', 'Poor nutrition and iron or vitamin deficiency'],
            'treatments': ['Stop supari, gutkha and paan completely', 'Mouth-opening exercises taught by a specialist', 'Medicines or injections into the stiff tissue', 'Iron and vitamin supplements if low', 'Surgery in severe cases', 'Lifelong follow-up for cancer'],
            'urgency': 'Stop supari and gutkha today, and see a dentist or oral surgeon this week.'
        },
        'hi': {
            'risk_level': 'high',
            'description': 'ओरल सबम्यूकस फाइब्रोसिस (OSMF) में मुंह की अंदरूनी परत सख्त और फीकी हो जाती है, जिससे मुंह कम खुलने लगता है। इसका सुपारी और गुटखे से गहरा संबंध है और यह कैंसर में बदल सकता है।',
            'symptoms': ['मुंह पहले जितना नहीं खुलता', 'मसालेदार खाने से जलन', 'गालों की अंदरूनी परत फीकी, सफेद या संगमरमर जैसी', 'गालों के अंदर सख्त पट्टियां महसूस होना', 'जीभ में अकड़न, सीटी बजाने या फूंकने में कठिनाई'],
            'causes': ['किसी भी रूप में सुपारी', 'गुटखा और पान मसाला', 'पान, तंबाकू के साथ या बिना', 'खराब पोषण, आयरन या विटामिन की कमी'],
            'treatments': ['सुपारी, गुटखा और पान पूरी तरह बंद करें', 'विशेषज्ञ द्वारा सिखाए गए मुंह खोलने के व्यायाम', 'दवाएं या सख्त हिस्से में इंजेक्शन', 'कमी होने पर आयरन और विटामिन', 'गंभीर मामलों में सर्जरी', 'कैंसर के लिए जीवनभर नियमित जांच'],
            'urgency': 'आज ही सुपारी और गुटखा बंद करें, और इसी सप्ताह दंत चिकित्सक या ओरल सर्जन से मिलें।'
        }
    },

    'Ulcers': {
        'en': {
            'risk_level': 'medium',
            'description': 'Mouth ulcers are painful sores that appear inside the mouth. Most heal within 1-2 weeks without treatment, but persistent ulcers need evaluation.',
            'symptoms': [
                'Painful round or oval sores',
                'White or yellow center with red border',
                'Burning sensation before appearing',
                'Difficulty eating spicy or acidic foods',
                'Swelling around the sore',
                'Tingling sensation in mouth',
                'Multiple sores at once',
                'Pain when talking or eating'
            ],
            'causes': [
                'Stress and anxiety',
                'Minor mouth injuries (biting cheek)',
                'Acidic or spicy foods',
                'Vitamin deficiencies (B12, iron, folate)',
                'Hormonal changes',
                'Food allergies or sensitivities',
                'Certain medications',
                'Weakened immune system'
            ],
            'treatments': [
                'Antiseptic mouthwash',
                'Pain-relieving gels (Benzocaine)',
                'Saltwater rinse (warm)',
                'Avoid spicy and acidic foods',
                'Vitamin B12 supplements',
                'Corticosteroid ointments',
                'Soft diet during healing',
                'Maintain good oral hygiene'
            ],
            'urgency': 'Monitor closely - See a dentist if ulcer persists beyond 2 weeks or recurs frequently.'
        },
        'hi': {
            'risk_level': 'medium',
            'description': 'मुंह के छाले दर्दनाक घाव हैं जो मुंह के अंदर दिखाई देते हैं। अधिकांश 1-2 सप्ताह में बिना उपचार के ठीक हो जाते हैं।',
            'symptoms': [
                'दर्दनाक गोल या अंडाकार घाव',
                'लाल बॉर्डर के साथ सफेद या पीला केंद्र',
                'प्रकट होने से पहले जलन',
                'मसालेदार खाना खाने में कठिनाई',
                'घाव के आसपास सूजन',
                'मुंह में झुनझुनी',
                'एक साथ कई घाव',
                'बात करने या खाने में दर्द'
            ],
            'causes': [
                'तनाव और चिंता',
                'मामूली मुंह की चोट',
                'अम्लीय या मसालेदार भोजन',
                'विटामिन की कमी (B12, आयरन)',
                'हार्मोनल परिवर्तन',
                'खाद्य एलर्जी',
                'कुछ दवाइयां',
                'कमजोर प्रतिरक्षा प्रणाली'
            ],
            'treatments': [
                'एंटीसेप्टिक माउथवॉश',
                'दर्द निवारक जेल',
                'गर्म नमक के पानी से गरारे',
                'मसालेदार भोजन से बचें',
                'विटामिन B12 सप्लीमेंट',
                'कॉर्टिकोस्टेरॉइड मलहम',
                'नरम आहार',
                'अच्छी मौखिक स्वच्छता'
            ],
            'urgency': 'निगरानी करें - यदि 2 सप्ताह से अधिक रहे या बार-बार हो तो दंत चिकित्सक से मिलें।'
        }
    },
    
    'Gingivitis': {
        'en': {
            'risk_level': 'medium',
            'description': 'Gingivitis is inflammation of the gums caused by bacterial infection. If left untreated, it can progress to periodontitis and eventual tooth loss.',
            'symptoms': [
                'Red, swollen gums',
                'Bleeding while brushing or flossing',
                'Bad breath (halitosis)',
                'Receding gums',
                'Tender or painful gums',
                'Soft, puffy gum tissue',
                'Dark red or purple gum color',
                'Spaces between teeth and gums'
            ],
            'causes': [
                'Poor oral hygiene',
                'Plaque and tartar buildup',
                'Smoking or tobacco use',
                'Diabetes',
                'Hormonal changes (pregnancy)',
                'Certain medications',
                'Dry mouth conditions',
                'Poor nutrition'
            ],
            'treatments': [
                'Professional dental cleaning (scaling)',
                'Improved brushing technique',
                'Daily flossing',
                'Antibacterial mouthwash',
                'Regular dental checkups',
                'Quit smoking',
                'Treat underlying conditions',
                'Soft-bristled toothbrush'
            ],
            'urgency': 'Schedule dental visit within 1-2 weeks for professional evaluation and cleaning.'
        },
        'hi': {
            'risk_level': 'medium',
            'description': 'मसूड़े की सूजन बैक्टीरिया के संक्रमण के कारण होती है। अनुपचारित छोड़ने पर यह पेरियोडोंटाइटिस में बदल सकती है।',
            'symptoms': [
                'लाल, सूजे हुए मसूड़े',
                'ब्रश करते समय खून आना',
                'सांसों की दुर्गंध',
                'मसूड़ों का पीछे हटना',
                'मसूड़ों में दर्द',
                'नरम, फूले हुए मसूड़े',
                'गहरे लाल मसूड़े',
                'दांतों और मसूड़ों के बीच गैप'
            ],
            'causes': [
                'खराब मौखिक स्वच्छता',
                'प्लाक और टार्टर जमाव',
                'धूम्रपान या तंबाकू',
                'मधुमेह',
                'हार्मोनल परिवर्तन (गर्भावस्था)',
                'कुछ दवाइयां',
                'सूखा मुंह',
                'खराब पोषण'
            ],
            'treatments': [
                'पेशेवर दंत सफाई (स्केलिंग)',
                'बेहतर ब्रशिंग तकनीक',
                'दैनिक फ्लॉसिंग',
                'एंटीबैक्टीरियल माउथवॉश',
                'नियमित दंत जांच',
                'धूम्रपान छोड़ें',
                'अंतर्निहित स्थितियों का इलाज',
                'नरम ब्रिसल वाला टूथब्रश'
            ],
            'urgency': 'पेशेवर मूल्यांकन और सफाई के लिए 1-2 सप्ताह के भीतर दंत चिकित्सक से मिलें।'
        }
    },
    
    'Caries': {
        'en': {
            'risk_level': 'medium',
            'description': 'Dental caries (cavities) are permanently damaged areas in teeth that develop into tiny holes. They are among the world\'s most common health problems.',
            'symptoms': [
                'Toothache or spontaneous pain',
                'Sensitivity to sweet, hot, or cold',
                'Visible holes or pits in teeth',
                'Brown, black, or white staining',
                'Bad breath',
                'Pain when biting down',
                'Visible dark spots on teeth',
                'Food getting stuck in teeth'
            ],
            'causes': [
                'Frequent snacking on sugary foods',
                'Sugary drinks consumption',
                'Poor brushing habits',
                'Bacteria in mouth',
                'Dry mouth',
                'Lack of fluoride',
                'Eating disorders',
                'Acid reflux (GERD)'
            ],
            'treatments': [
                'Dental fillings (amalgam or composite)',
                'Dental crowns (severe decay)',
                'Root canal treatment',
                'Fluoride treatments',
                'Tooth extraction (if necessary)',
                'Dental sealants',
                'Improved oral hygiene',
                'Dietary changes'
            ],
            'urgency': 'Schedule dental appointment within 1-2 weeks to prevent further decay and complications.'
        },
        'hi': {
            'risk_level': 'medium',
            'description': 'दंत क्षय (कैविटी) दांतों में स्थायी रूप से क्षतिग्रस्त क्षेत्र हैं जो छोटे छेद बन जाते हैं। ये दुनिया की सबसे आम स्वास्थ्य समस्याओं में से एक है।',
            'symptoms': [
                'दांत दर्द',
                'मीठे, गर्म या ठंडे के प्रति संवेदनशीलता',
                'दांतों में दिखाई देने वाले छेद',
                'भूरे, काले या सफेद दाग',
                'सांसों की दुर्गंध',
                'काटते समय दर्द',
                'दांतों पर काले धब्बे',
                'दांतों में खाना फंसना'
            ],
            'causes': [
                'मीठे खाद्य पदार्थों का बार-बार सेवन',
                'शर्करा युक्त पेय',
                'खराब ब्रशिंग आदतें',
                'मुंह में बैक्टीरिया',
                'सूखा मुंह',
                'फ्लोराइड की कमी',
                'खाने के विकार',
                'एसिड रिफ्लक्स'
            ],
            'treatments': [
                'डेंटल फिलिंग',
                'डेंटल क्राउन (गंभीर सड़न)',
                'रूट कैनाल उपचार',
                'फ्लोराइड उपचार',
                'दांत निकालना (यदि आवश्यक)',
                'डेंटल सीलेंट',
                'बेहतर मौखिक स्वच्छता',
                'आहार में बदलाव'
            ],
            'urgency': 'आगे की सड़न को रोकने के लिए 1-2 सप्ताह के भीतर दंत चिकित्सक से मिलें।'
        }
    },
    
    'Calculus': {
        'en': {
            'risk_level': 'low',
            'description': 'Calculus (tartar) is hardened dental plaque that has mineralized on teeth. It cannot be removed by regular brushing and requires professional cleaning.',
            'symptoms': [
                'Yellow or brown deposits on teeth',
                'Rough feeling on tooth surface',
                'Bad breath',
                'Gum irritation and inflammation',
                'Bleeding gums',
                'Teeth appear darker',
                'Buildup along gum line',
                'Receding gums'
            ],
            'causes': [
                'Poor oral hygiene',
                'Not flossing regularly',
                'Smoking or tobacco use',
                'Dry mouth conditions',
                'Diet high in sugar and starch',
                'Irregular dental visits',
                'Certain medications',
                'Age-related changes'
            ],
            'treatments': [
                'Professional scaling and cleaning',
                'Root planing',
                'Improved daily oral hygiene',
                'Electric toothbrush',
                'Regular dental cleanings (every 6 months)',
                'Tartar-control toothpaste',
                'Antiseptic mouthwash',
                'Dietary modifications'
            ],
            'urgency': 'Schedule professional dental cleaning within 1 month to prevent gum disease.'
        },
        'hi': {
            'risk_level': 'low',
            'description': 'कैलकुलस (टार्टर) कठोर दंत पट्टिका है जो दांतों पर खनिज हो गई है। इसे नियमित ब्रश से नहीं हटाया जा सकता।',
            'symptoms': [
                'दांतों पर पीले या भूरे जमाव',
                'दांतों की सतह पर खुरदरापन',
                'सांसों की दुर्गंध',
                'मसूड़ों में जलन और सूजन',
                'मसूड़ों से खून',
                'दांत गहरे दिखना',
                'मसूड़ों की रेखा पर जमाव',
                'मसूड़ों का पीछे हटना'
            ],
            'causes': [
                'खराब मौखिक स्वच्छता',
                'नियमित फ्लॉसिंग न करना',
                'धूम्रपान या तंबाकू',
                'सूखा मुंह',
                'चीनी और स्टार्च युक्त आहार',
                'अनियमित दंत जांच',
                'कुछ दवाइयां',
                'उम्र से संबंधित परिवर्तन'
            ],
            'treatments': [
                'पेशेवर स्केलिंग और सफाई',
                'रूट प्लानिंग',
                'बेहतर दैनिक मौखिक स्वच्छता',
                'इलेक्ट्रिक टूथब्रश',
                'नियमित दंत सफाई (हर 6 महीने)',
                'टार्टर-कंट्रोल टूथपेस्ट',
                'एंटीसेप्टिक माउथवॉश',
                'आहार में संशोधन'
            ],
            'urgency': 'मसूड़ों की बीमारी को रोकने के लिए 1 महीने के भीतर पेशेवर दंत सफाई करवाएं।'
        }
    },
    
    'Tooth Discoloration': {
        'en': {
            'risk_level': 'low',
            'description': 'Tooth discoloration refers to staining or color changes in teeth. It can be extrinsic (surface stains) or intrinsic (internal discoloration).',
            'symptoms': [
                'Yellow or brown teeth',
                'White spots on teeth',
                'Gray or dark colored teeth',
                'Uneven tooth coloring',
                'Stains between teeth',
                'Dull appearance of teeth',
                'Brownish spots near gum line',
                'Discoloration after injury'
            ],
            'causes': [
                'Coffee, tea, or red wine consumption',
                'Tobacco use',
                'Poor dental hygiene',
                'Certain medications (tetracycline)',
                'Aging',
                'Excessive fluoride (fluorosis)',
                'Dental trauma',
                'Genetic factors'
            ],
            'treatments': [
                'Professional teeth whitening',
                'Whitening toothpaste',
                'Dental veneers',
                'Dental bonding',
                'Better oral hygiene routine',
                'Avoiding staining foods/drinks',
                'At-home whitening kits',
                'Dental crowns (severe cases)'
            ],
            'urgency': 'Non-urgent - Cosmetic concern. Consult dentist at your convenience for whitening options.'
        },
        'hi': {
            'risk_level': 'low',
            'description': 'दांतों का मलिनकिरण दांतों में दाग या रंग परिवर्तन को संदर्भित करता है। यह बाहरी (सतह के दाग) या आंतरिक हो सकता है।',
            'symptoms': [
                'पीले या भूरे दांत',
                'दांतों पर सफेद धब्बे',
                'धूसर या गहरे रंग के दांत',
                'असमान दांतों का रंग',
                'दांतों के बीच दाग',
                'दांतों की सुस्त उपस्थिति',
                'मसूड़ों की रेखा के पास भूरे धब्बे',
                'चोट के बाद मलिनकिरण'
            ],
            'causes': [
                'कॉफी, चाय या रेड वाइन',
                'तंबाकू का उपयोग',
                'खराब दंत स्वच्छता',
                'कुछ दवाइयां (टेट्रासाइक्लिन)',
                'उम्र बढ़ना',
                'अत्यधिक फ्लोराइड',
                'दंत आघात',
                'आनुवंशिक कारक'
            ],
            'treatments': [
                'पेशेवर दांत सफेद करना',
                'व्हाइटनिंग टूथपेस्ट',
                'डेंटल वेनीर्स',
                'डेंटल बॉन्डिंग',
                'बेहतर मौखिक स्वच्छता',
                'दाग लगाने वाले खाद्य पदार्थों से बचें',
                'होम व्हाइटनिंग किट',
                'डेंटल क्राउन (गंभीर मामले)'
            ],
            'urgency': 'गैर-जरूरी - सौंदर्य संबंधी चिंता। व्हाइटनिंग विकल्पों के लिए अपनी सुविधा अनुसार दंत चिकित्सक से मिलें।'
        }
    },
    
    'Hypodontia': {
        'en': {
            'risk_level': 'low',
            'description': 'Hypodontia is a developmental condition where one or more teeth fail to develop. It can affect dental function, appearance, and jaw development.',
            'symptoms': [
                'Visible gaps between teeth',
                'Difficulty chewing properly',
                'Speech difficulties',
                'Jawbone development issues',
                'Misalignment of existing teeth',
                'Aesthetic concerns',
                'Baby teeth that don\'t fall out',
                'Smaller than normal teeth'
            ],
            'causes': [
                'Genetic factors (inherited)',
                'Developmental abnormalities',
                'Trauma during tooth development',
                'Radiation therapy',
                'Certain genetic syndromes',
                'Environmental factors',
                'Infections during pregnancy',
                'Unknown causes'
            ],
            'treatments': [
                'Dental implants',
                'Fixed dental bridges',
                'Removable partial dentures',
                'Orthodontic treatment (braces)',
                'Space maintainers (for children)',
                'Dental bonding',
                'Resin-retained bridges',
                'Regular monitoring'
            ],
            'urgency': 'Non-urgent - Consult a dentist or orthodontist for evaluation of treatment options.'
        },
        'hi': {
            'risk_level': 'low',
            'description': 'हाइपोडोंटिया एक विकासात्मक स्थिति है जहां एक या अधिक दांत विकसित नहीं होते। यह दंत कार्य और जबड़े के विकास को प्रभावित कर सकता है।',
            'symptoms': [
                'दांतों के बीच दिखाई देने वाले गैप',
                'ठीक से चबाने में कठिनाई',
                'बोलने में कठिनाई',
                'जबड़े के विकास की समस्या',
                'मौजूदा दांतों का गलत संरेखण',
                'सौंदर्य संबंधी चिंताएं',
                'दूध के दांत जो नहीं गिरते',
                'सामान्य से छोटे दांत'
            ],
            'causes': [
                'आनुवंशिक कारक (विरासत में मिला)',
                'विकासात्मक असामान्यताएं',
                'दांत विकास के दौरान आघात',
                'विकिरण चिकित्सा',
                'कुछ आनुवंशिक सिंड्रोम',
                'पर्यावरणीय कारक',
                'गर्भावस्था के दौरान संक्रमण',
                'अज्ञात कारण'
            ],
            'treatments': [
                'डेंटल इम्प्लांट',
                'फिक्स्ड डेंटल ब्रिज',
                'रिमूवेबल पार्शियल डेंचर',
                'ऑर्थोडॉन्टिक उपचार (ब्रेसेस)',
                'स्पेस मेंटेनर (बच्चों के लिए)',
                'डेंटल बॉन्डिंग',
                'रेजिन-रिटेन्ड ब्रिज',
                'नियमित निगरानी'
            ],
            'urgency': 'गैर-जरूरी - उपचार विकल्पों के मूल्यांकन के लिए दंत चिकित्सक या ऑर्थोडॉन्टिस्ट से मिलें।'
        }
    },
    
    'Normal_Mouth': {
        'en': {
            'risk_level': 'low',
            'description': 'This photo does not resemble any of the conditions this tool looks for. A photo cannot show everything, so keep up regular dental checkups.',
            'symptoms': [
                'Pink and firm gums',
                'No bleeding when brushing',
                'Fresh breath',
                'Clean teeth without visible plaque',
                'No pain or sensitivity',
                'Properly aligned teeth',
                'No visible cavities or decay',
                'Healthy tongue color'
            ],
            'causes': [],
            'treatments': [
                'Continue brushing twice daily (2 minutes)',
                'Floss once daily',
                'Use fluoride toothpaste',
                'Regular dental checkups (every 6 months)',
                'Maintain balanced diet',
                'Limit sugary foods and drinks',
                'Stay hydrated',
                'Replace toothbrush every 3-4 months'
            ],
            'urgency': 'Routine dental checkup every 6 months to maintain optimal oral health.'
        },
        'hi': {
            'risk_level': 'low',
            'description': 'यह फोटो उन स्थितियों से मेल नहीं खाती जिन्हें यह टूल पहचानता है। फोटो में सब कुछ नहीं दिखता, इसलिए नियमित दंत जांच कराते रहें।',
            'symptoms': [
                'गुलाबी और मजबूत मसूड़े',
                'ब्रश करते समय खून नहीं आता',
                'ताजी सांस',
                'बिना प्लाक के साफ दांत',
                'कोई दर्द या संवेदनशीलता नहीं',
                'ठीक से संरेखित दांत',
                'कोई दिखाई देने वाली कैविटी नहीं',
                'स्वस्थ जीभ का रंग'
            ],
            'causes': [],
            'treatments': [
                'दिन में दो बार ब्रश करना जारी रखें',
                'रोजाना फ्लॉस करें',
                'फ्लोराइड टूथपेस्ट का उपयोग करें',
                'नियमित दंत जांच (हर 6 महीने)',
                'संतुलित आहार बनाए रखें',
                'मीठे खाद्य पदार्थ सीमित करें',
                'हाइड्रेटेड रहें',
                'हर 3-4 महीने में टूथब्रश बदलें'
            ],
            'urgency': 'इष्टतम मौखिक स्वास्थ्य बनाए रखने के लिए हर 6 महीने में नियमित दंत जांच।'
        }
    }
}


def translate(key, lang='en'):
    """Interface string in the requested language, falling back to English, then to the key itself."""
    return TRANSLATIONS.get(lang, {}).get(key) or TRANSLATIONS['en'].get(key, key)


def get_disease_info(disease_key, lang='en'):
    """Condition information in the requested language, falling back to English."""
    entry = DISEASE_DATABASE.get(disease_key)
    return entry.get(lang, entry['en']) if entry else None
