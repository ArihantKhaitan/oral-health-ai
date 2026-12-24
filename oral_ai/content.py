"""All user-facing text: interface strings and condition information, in English and Hindi."""

TRANSLATIONS = {
    'en': {
        # App title and navigation
        'app_title': '🦷 Oral Health AI',
        
        # Risk Assessment
        'risk_title': 'Risk Assessment',
        'risk_subtitle': 'Answer these questions to assess your oral health risk factors',
        'risk_tobacco': 'Do you use tobacco or gutkha?',
        'risk_paan': 'Do you consume paan or betel?',
        'risk_smoke': 'Do you smoke?',
        'risk_alcohol': 'Do you consume alcohol regularly?',
        'risk_high': 'HIGH RISK',
        'risk_medium': 'MODERATE RISK',
        'risk_low': 'LOW RISK',
        'risk_high_msg': 'You have multiple risk factors for oral cancer. Regular screening is strongly recommended!',
        'risk_medium_msg': 'You have some risk factors. Consider regular dental checkups.',
        'risk_low_msg': 'None of these risk factors. Keep up good oral hygiene.',
        
        # Image Upload
        'upload_title': 'Upload or Capture Image',
        'upload_tab': '📁 Upload Image',
        'camera_tab': '📷 Camera',
        'upload_prompt': 'Upload a clear image of your mouth or teeth',
        'camera_enable': '📷 Enable Camera',
        'camera_disable': '❌ Disable Camera',
        'camera_prompt': 'Position your camera to capture a clear image of the affected area',
        'analyze_btn': '🔍 Analyze Image',
        'analyzing': 'Analyzing your image...',
        'clear_btn': '🗑️ Clear & Start Over',
        
        # Results
        'results_title': 'Analysis Results',
        'confidence': 'AI Confidence Score',
        'urgency': 'Recommended Action',
        'causes_title': 'Common Causes',
        'treatment_title': 'Treatment Options',
        'all_scores': 'View All Prediction Scores',
        'heatmap_desc': 'Red and yellow areas pushed the AI towards its answer. Blue areas did not.',
        'original_image': 'Original Image',
        'heatmap_image': 'AI Focus Areas',
        
        # Footer
        'find_dentist': 'Find Dentists Near You',
        'disclaimer_title': 'IMPORTANT MEDICAL DISCLAIMER',
        'disclaimer_text': 'This AI tool is intended for SCREENING PURPOSES ONLY and should not be used as a substitute for professional medical diagnosis. It misses some cancers and raises some false alarms. Always consult a qualified healthcare professional for proper diagnosis and treatment.',
        
        # Sidebar
        'language': 'Language',
        'model_performance': 'Model Performance',
        'accuracy': 'Overall Accuracy',
        'conditions': 'Detectable Conditions',
        
        # Disease names
        'disease_Oral_Cancer': 'Oral Cancer',
        'disease_Ulcers': 'Mouth Ulcers',
        'disease_Gingivitis': 'Gingivitis',
        'disease_Caries': 'Dental Caries (Cavities)',
        'disease_Calculus': 'Calculus (Tartar)',
        'disease_Tooth Discoloration': 'Tooth Discoloration',
        'disease_Hypodontia': 'Hypodontia',
        'disease_Normal_Mouth': 'Healthy Mouth',
        
        # Misc
        # Added in v4
        'intro': 'Take a clear photo of your mouth and get a first check in English or Hindi. This is a screening aid, not a diagnosis.',
        'choose_language': 'Language / भाषा',
        'warn_title': 'Warning Signs',
        'warn_subtitle': 'Tick anything you have right now. These matter more than any photo.',
        'warn_sore': 'A sore or ulcer that has not healed in 2 weeks',
        'warn_patch': 'A white or red patch that does not rub off',
        'warn_lump': 'A lump or thickening in the mouth, cheek or neck',
        'warn_bleed': 'Unexplained bleeding or numbness in the mouth',
        'warn_open': 'Difficulty opening the mouth, or burning with spicy food',
        'warn_swallow': 'Pain or difficulty when swallowing',
        'warn_msg': 'You ticked a warning sign. Please see a dentist or doctor this week, whatever the photo result says.',
        'enable_camera_hint': 'Press the button above to turn on the camera',
        'photo_tips_title': 'Tips for a good photo',
        'photo_tips': ['Use daylight or your phone flash', 'Fill the frame with the area that worries you', 'Hold still and tap to focus', 'Wipe the lens first'],
        'selected_image': 'Selected Image',
        'bad_image': 'This file could not be opened as a photo. Please try a JPG, PNG or WEBP.',
        'model_missing': 'The AI model could not be loaded, so photos cannot be analysed right now.',
        'analysis_failed': 'Something went wrong while analysing this photo. Please try again.',
        'closest_match': 'Closest match',
        'unsure_title': 'Not sure',
        'unsure_msg': 'The AI could not settle on one answer for this photo. Try a closer, brighter photo. If something in your mouth worries you, see a dentist.',
        'unsure_candidates': 'Most likely matches',
        'not_mouth_title': 'This does not look like a mouth',
        'not_mouth_msg': 'Please upload a close, clear photo of the inside of your mouth, your teeth or your lips.',
        'suspicious_title': 'Suspicious-lesion score',
        'suspicious_desc': 'How much this photo resembles cancer or a pre-cancerous condition, all four types added together.',
        'suspicious_flag': 'Above the alert level. Please have this looked at by a dentist or doctor this week, even if another condition is listed first.',
        'suspicious_ok': 'Below the alert level. This does not rule out cancer.',
        'alert_level': 'alert level',
        'quality_title': 'Photo quality',
        'quality_small': 'The photo is very small, so detail is missing.',
        'quality_dark': 'The photo is too dark.',
        'quality_bright': 'The photo is overexposed.',
        'quality_blur': 'The photo looks blurry.',
        'quality_retake': 'The result may be unreliable. A better photo is worth taking.',
        'signs_shown': 'Typical signs',
        'legend_high': 'High attention',
        'legend_mid': 'Medium attention',
        'legend_low': 'Low attention',
        'download_report': 'Download report',
        'report_title': 'Oral screening report',
        'report_scores': 'Closest matches',
        'report_date': 'Date',
        'report_risk': 'Risk factors reported',
        'report_warn': 'Warning signs reported',
        'report_none': 'None reported',
        'report_note': 'Show this page to your dentist. To save it as a PDF, open it and choose Print, then Save as PDF.',
        'privacy': 'Your photo is analysed in memory and is not saved by this app.',
        'balanced_accuracy': 'Average per condition',
        'cancer_sens': 'Suspicious lesions caught',
        'healthy_spec': 'Other photos not flagged',
        'metrics_note': 'Measured on photos kept out of training, with duplicate copies removed.',
        'tested_on': 'Test photos',
        'links': 'Links',
        'disease_Leukoplakia': 'Leukoplakia (white patch)',
        'disease_Lichen_Planus': 'Oral Lichen Planus',
        'disease_Submucous_Fibrosis': 'Oral Submucous Fibrosis',
        'disease_Not_A_Mouth': 'Not a mouth photo',
    },
    
    'hi': {
        # App title and navigation
        'app_title': '🦷 मौखिक स्वास्थ्य AI',
        
        # Risk Assessment
        'risk_title': 'जोखिम मूल्यांकन',
        'risk_subtitle': 'अपने मौखिक स्वास्थ्य जोखिम कारकों का आकलन करने के लिए इन प्रश्नों का उत्तर दें',
        'risk_tobacco': 'क्या आप तंबाकू या गुटखा का उपयोग करते हैं?',
        'risk_paan': 'क्या आप पान या सुपारी खाते हैं?',
        'risk_smoke': 'क्या आप धूम्रपान करते हैं?',
        'risk_alcohol': 'क्या आप नियमित रूप से शराब पीते हैं?',
        'risk_high': 'उच्च जोखिम',
        'risk_medium': 'मध्यम जोखिम',
        'risk_low': 'कम जोखिम',
        'risk_high_msg': 'आपके पास मुंह के कैंसर के कई जोखिम कारक हैं। नियमित जांच की दृढ़ता से अनुशंसा की जाती है!',
        'risk_medium_msg': 'आपके पास कुछ जोखिम कारक हैं। नियमित दंत जांच पर विचार करें।',
        'risk_low_msg': 'बहुत बढ़िया! कोई प्रमुख जोखिम कारक नहीं। अच्छी मौखिक स्वच्छता बनाए रखें!',
        
        # Image Upload
        'upload_title': 'छवि अपलोड या कैप्चर करें',
        'upload_tab': '📁 छवि अपलोड',
        'camera_tab': '📷 कैमरा',
        'upload_prompt': 'अपने मुंह या दांतों की एक स्पष्ट छवि अपलोड करें',
        'camera_enable': '📷 कैमरा चालू करें',
        'camera_disable': '❌ कैमरा बंद करें',
        'camera_prompt': 'प्रभावित क्षेत्र की स्पष्ट छवि लेने के लिए अपना कैमरा स्थित करें',
        'analyze_btn': '🔍 छवि का विश्लेषण करें',
        'analyzing': 'आपकी छवि का विश्लेषण किया जा रहा है...',
        'clear_btn': '🗑️ साफ़ करें और फिर से शुरू करें',
        
        # Results
        'results_title': 'विश्लेषण परिणाम',
        'confidence': 'AI विश्वास स्कोर',
        'urgency': 'अनुशंसित कार्रवाई',
        'causes_title': 'सामान्य कारण',
        'treatment_title': 'उपचार विकल्प',
        'all_scores': 'सभी भविष्यवाणी स्कोर देखें',
        'heatmap_desc': 'लाल और पीले हिस्सों ने AI को इस उत्तर की ओर बढ़ाया। नीले हिस्सों ने नहीं।',
        'original_image': 'मूल छवि',
        'heatmap_image': 'AI फोकस क्षेत्र',
        
        # Footer
        'find_dentist': 'अपने पास दंत चिकित्सक खोजें',
        'disclaimer_title': 'महत्वपूर्ण चिकित्सा अस्वीकरण',
        'disclaimer_text': 'यह AI उपकरण केवल स्क्रीनिंग उद्देश्यों के लिए है और पेशेवर चिकित्सा निदान का विकल्प नहीं है। यह कुछ कैंसर छोड़ सकता है और कुछ गलत चेतावनियां दे सकता है। उचित निदान और उपचार के लिए हमेशा योग्य स्वास्थ्य पेशेवर से परामर्श करें।',
        
        # Sidebar
        'language': 'भाषा',
        'model_performance': 'मॉडल प्रदर्शन',
        'accuracy': 'समग्र सटीकता',
        'conditions': 'पता लगाने योग्य स्थितियां',
        
        # Disease names
        'disease_Oral_Cancer': 'मुंह का कैंसर',
        'disease_Ulcers': 'मुंह के छाले',
        'disease_Gingivitis': 'मसूड़ों की सूजन',
        'disease_Caries': 'दांतों की सड़न (कैविटी)',
        'disease_Calculus': 'कैलकुलस (टार्टर)',
        'disease_Tooth Discoloration': 'दांतों का मलिनकिरण',
        'disease_Hypodontia': 'हाइपोडोंटिया',
        'disease_Normal_Mouth': 'स्वस्थ मुंह',
        
        # Misc
        # Added in v4
        'intro': 'अपने मुंह की साफ़ फोटो लें और हिंदी या अंग्रेज़ी में शुरुआती जांच पाएं। यह केवल स्क्रीनिंग में मदद करता है, निदान नहीं है।',
        'choose_language': 'Language / भाषा',
        'warn_title': 'चेतावनी के संकेत',
        'warn_subtitle': 'जो अभी आपको है, उस पर टिक करें। ये किसी भी फोटो से ज़्यादा मायने रखते हैं।',
        'warn_sore': 'घाव या छाला जो 2 सप्ताह में ठीक नहीं हुआ',
        'warn_patch': 'सफेद या लाल धब्बा जो रगड़ने से नहीं हटता',
        'warn_lump': 'मुंह, गाल या गर्दन में गांठ या मोटापन',
        'warn_bleed': 'मुंह में बिना कारण खून आना या सुन्नपन',
        'warn_open': 'मुंह खोलने में कठिनाई, या मसालेदार खाने से जलन',
        'warn_swallow': 'निगलने में दर्द या कठिनाई',
        'warn_msg': 'आपने चेतावनी का संकेत चुना है। फोटो का परिणाम कुछ भी हो, इसी सप्ताह दंत चिकित्सक या डॉक्टर से मिलें।',
        'enable_camera_hint': 'कैमरा चालू करने के लिए ऊपर का बटन दबाएं',
        'photo_tips_title': 'अच्छी फोटो के लिए सुझाव',
        'photo_tips': ['दिन की रोशनी या फोन की फ्लैश का उपयोग करें', 'जिस जगह की चिंता है, उसे फ्रेम में पूरा भरें', 'फोन स्थिर रखें और फोकस के लिए टैप करें', 'पहले लेंस साफ़ करें'],
        'selected_image': 'चुनी गई छवि',
        'bad_image': 'यह फ़ाइल फोटो के रूप में नहीं खुली। कृपया JPG, PNG या WEBP आज़माएं।',
        'model_missing': 'AI मॉडल लोड नहीं हो सका, इसलिए अभी फोटो की जांच नहीं हो सकती।',
        'analysis_failed': 'फोटो की जांच में कुछ गड़बड़ी हुई। कृपया फिर से प्रयास करें।',
        'closest_match': 'सबसे मिलती-जुलती स्थिति',
        'unsure_title': 'निश्चित नहीं',
        'unsure_msg': 'AI इस फोटो के लिए एक उत्तर तय नहीं कर सका। पास से और अच्छी रोशनी में फोटो लें। मुंह में कुछ चिंताजनक लगे तो दंत चिकित्सक से मिलें।',
        'unsure_candidates': 'सबसे संभावित स्थितियां',
        'not_mouth_title': 'यह मुंह की फोटो नहीं लगती',
        'not_mouth_msg': 'कृपया मुंह के अंदर, दांतों या होंठों की पास से ली गई साफ़ फोटो अपलोड करें।',
        'suspicious_title': 'संदिग्ध घाव स्कोर',
        'suspicious_desc': 'यह फोटो कैंसर या कैंसर-पूर्व स्थिति से कितनी मिलती है, चारों प्रकार जोड़कर।',
        'suspicious_flag': 'चेतावनी स्तर से ऊपर। पहले कोई दूसरी स्थिति दिखे तब भी इसी सप्ताह दंत चिकित्सक या डॉक्टर को दिखाएं।',
        'suspicious_ok': 'चेतावनी स्तर से नीचे। इससे कैंसर की संभावना समाप्त नहीं होती।',
        'alert_level': 'चेतावनी स्तर',
        'quality_title': 'फोटो की गुणवत्ता',
        'quality_small': 'फोटो बहुत छोटी है, इसलिए बारीकियां नहीं दिखतीं।',
        'quality_dark': 'फोटो बहुत अंधेरी है।',
        'quality_bright': 'फोटो में रोशनी बहुत ज़्यादा है।',
        'quality_blur': 'फोटो धुंधली लगती है।',
        'quality_retake': 'परिणाम गलत हो सकता है। बेहतर फोटो लेना अच्छा रहेगा।',
        'signs_shown': 'सामान्य संकेत',
        'legend_high': 'अधिक ध्यान',
        'legend_mid': 'मध्यम ध्यान',
        'legend_low': 'कम ध्यान',
        'download_report': 'रिपोर्ट डाउनलोड करें',
        'report_title': 'मौखिक जांच रिपोर्ट',
        'report_scores': 'सबसे मिलती-जुलती स्थितियां',
        'report_date': 'तारीख',
        'report_risk': 'बताए गए जोखिम कारक',
        'report_warn': 'बताए गए चेतावनी संकेत',
        'report_none': 'कोई नहीं',
        'report_note': 'यह पेज अपने दंत चिकित्सक को दिखाएं। PDF बनाने के लिए इसे खोलें, Print चुनें, फिर Save as PDF।',
        'privacy': 'आपकी फोटो की जांच केवल मेमोरी में होती है और यह ऐप उसे सेव नहीं करता।',
        'balanced_accuracy': 'प्रति स्थिति औसत',
        'cancer_sens': 'पकड़े गए संदिग्ध घाव',
        'healthy_spec': 'बिना चेतावनी वाली अन्य फोटो',
        'metrics_note': 'प्रशिक्षण से अलग रखी गई फोटो पर मापा गया, डुप्लिकेट हटाकर।',
        'tested_on': 'परीक्षण फोटो',
        'links': 'लिंक',
        'disease_Leukoplakia': 'ल्यूकोप्लाकिया (सफेद धब्बा)',
        'disease_Lichen_Planus': 'ओरल लाइकेन प्लेनस',
        'disease_Submucous_Fibrosis': 'ओरल सबम्यूकस फाइब्रोसिस',
        'disease_Not_A_Mouth': 'मुंह की फोटो नहीं',
    }
}


DISEASE_DATABASE = {
    'Oral_Cancer': {
        'en': {
            'name': 'Oral Cancer',
            'emoji': '🚨',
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
            'name': 'मुंह का कैंसर',
            'emoji': '🚨',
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
            'name': 'Leukoplakia (white patch)', 'emoji': '⚠️', 'risk_level': 'high',
            'description': 'Leukoplakia is a white patch in the mouth that cannot be rubbed off and has no other explanation. Most patches never become cancer, but some do, so every one needs to be examined.',
            'symptoms': ['White or grey patch that does not wipe away', 'Patch may be flat, thick or rough', 'Usually on the cheek, gum, tongue or floor of the mouth', 'Often painless', 'Red areas within the patch are a more serious sign'],
            'causes': ['Chewing or smoking tobacco', 'Paan, gutkha and areca nut (supari)', 'Heavy alcohol use', 'Constant rubbing from a sharp tooth or denture'],
            'treatments': ['Stop all tobacco, gutkha and supari', 'Biopsy to check for early cell changes', 'Removal of the patch if changes are found', 'Smoothing sharp teeth or fixing dentures', 'Regular follow-up, even after it clears'],
            'urgency': 'See a dentist or oral medicine specialist this week. Ask whether a biopsy is needed.'
        },
        'hi': {
            'name': 'ल्यूकोप्लाकिया (सफेद धब्बा)', 'emoji': '⚠️', 'risk_level': 'high',
            'description': 'ल्यूकोप्लाकिया मुंह में ऐसा सफेद धब्बा है जो रगड़ने से नहीं हटता और जिसका कोई और कारण नहीं मिलता। ज़्यादातर धब्बे कैंसर नहीं बनते, लेकिन कुछ बन सकते हैं, इसलिए हर धब्बे की जांच जरूरी है।',
            'symptoms': ['सफेद या भूरा धब्बा जो पोंछने से नहीं हटता', 'धब्बा सपाट, मोटा या खुरदरा हो सकता है', 'अक्सर गाल, मसूड़े, जीभ या जीभ के नीचे', 'अक्सर दर्द नहीं होता', 'धब्बे में लाल हिस्सा ज़्यादा गंभीर संकेत है'],
            'causes': ['तंबाकू चबाना या धूम्रपान', 'पान, गुटखा और सुपारी', 'अत्यधिक शराब', 'नुकीले दांत या डेन्चर की लगातार रगड़'],
            'treatments': ['तंबाकू, गुटखा और सुपारी पूरी तरह बंद करें', 'शुरुआती बदलाव देखने के लिए बायोप्सी', 'बदलाव मिलने पर धब्बा हटाना', 'नुकीले दांत या डेन्चर ठीक करवाना', 'ठीक होने के बाद भी नियमित जांच'],
            'urgency': 'इसी सप्ताह दंत चिकित्सक या ओरल मेडिसिन विशेषज्ञ से मिलें। पूछें कि बायोप्सी की जरूरत है या नहीं।'
        }
    },

    'Lichen_Planus': {
        'en': {
            'name': 'Oral Lichen Planus', 'emoji': '⚠️', 'risk_level': 'medium',
            'description': 'Oral lichen planus is a long-term inflammation of the mouth lining caused by the immune system. It is not contagious. A small number of cases turn into cancer over many years, so it needs regular checks.',
            'symptoms': ['Lacy white lines, often on both cheeks', 'Red, swollen or sore areas', 'Burning with hot, sour or spicy food', 'Open sores in more severe cases', 'Tender, peeling gums'],
            'causes': ['Immune system reaction, exact cause unknown', 'Reaction to some medicines', 'Reaction to some dental filling materials', 'Linked with hepatitis C in some people'],
            'treatments': ['Steroid gel or mouthwash prescribed by a doctor', 'Avoiding spicy, sour and very hot food', 'Avoiding tobacco and alcohol', 'Biopsy to confirm the diagnosis', 'Check-up at least once a year'],
            'urgency': 'See a dentist or oral medicine specialist within 1-2 weeks, sooner if there are open sores.'
        },
        'hi': {
            'name': 'ओरल लाइकेन प्लेनस', 'emoji': '⚠️', 'risk_level': 'medium',
            'description': 'ओरल लाइकेन प्लेनस मुंह की परत की लंबे समय तक रहने वाली सूजन है, जो प्रतिरक्षा प्रणाली के कारण होती है। यह फैलने वाली बीमारी नहीं है। कई वर्षों में कुछ मामलों में कैंसर बन सकता है, इसलिए नियमित जांच जरूरी है।',
            'symptoms': ['जाली जैसी सफेद लकीरें, अक्सर दोनों गालों पर', 'लाल, सूजे या दर्द वाले हिस्से', 'गर्म, खट्टे या मसालेदार खाने से जलन', 'गंभीर मामलों में खुले घाव', 'मसूड़ों में दर्द और परत उतरना'],
            'causes': ['प्रतिरक्षा प्रणाली की प्रतिक्रिया, सही कारण अज्ञात', 'कुछ दवाओं की प्रतिक्रिया', 'दांत भरने की कुछ सामग्री की प्रतिक्रिया', 'कुछ लोगों में हेपेटाइटिस C से संबंध'],
            'treatments': ['डॉक्टर द्वारा दिया गया स्टेरॉयड जेल या माउथवॉश', 'मसालेदार, खट्टे और बहुत गर्म खाने से बचें', 'तंबाकू और शराब से बचें', 'पुष्टि के लिए बायोप्सी', 'साल में कम से कम एक बार जांच'],
            'urgency': '1-2 सप्ताह में दंत चिकित्सक या ओरल मेडिसिन विशेषज्ञ से मिलें। खुले घाव हों तो और जल्दी मिलें।'
        }
    },

    'Submucous_Fibrosis': {
        'en': {
            'name': 'Oral Submucous Fibrosis', 'emoji': '⚠️', 'risk_level': 'high',
            'description': 'Oral submucous fibrosis (OSMF) makes the lining of the mouth stiff and pale, so the mouth opens less and less. It is strongly linked to supari and gutkha, and it can turn into cancer.',
            'symptoms': ['Mouth does not open as wide as before', 'Burning with spicy food', 'Pale, white or marbled lining of the cheeks', 'Tight bands felt inside the cheeks', 'Stiff tongue, or trouble whistling or blowing'],
            'causes': ['Areca nut (supari) in any form', 'Gutkha and pan masala', 'Paan, with or without tobacco', 'Poor nutrition and iron or vitamin deficiency'],
            'treatments': ['Stop supari, gutkha and paan completely', 'Mouth-opening exercises taught by a specialist', 'Medicines or injections into the stiff tissue', 'Iron and vitamin supplements if low', 'Surgery in severe cases', 'Lifelong follow-up for cancer'],
            'urgency': 'Stop supari and gutkha today, and see a dentist or oral surgeon this week.'
        },
        'hi': {
            'name': 'ओरल सबम्यूकस फाइब्रोसिस', 'emoji': '⚠️', 'risk_level': 'high',
            'description': 'ओरल सबम्यूकस फाइब्रोसिस (OSMF) में मुंह की अंदरूनी परत सख्त और फीकी हो जाती है, जिससे मुंह कम खुलने लगता है। इसका सुपारी और गुटखे से गहरा संबंध है और यह कैंसर में बदल सकता है।',
            'symptoms': ['मुंह पहले जितना नहीं खुलता', 'मसालेदार खाने से जलन', 'गालों की अंदरूनी परत फीकी, सफेद या संगमरमर जैसी', 'गालों के अंदर सख्त पट्टियां महसूस होना', 'जीभ में अकड़न, सीटी बजाने या फूंकने में कठिनाई'],
            'causes': ['किसी भी रूप में सुपारी', 'गुटखा और पान मसाला', 'पान, तंबाकू के साथ या बिना', 'खराब पोषण, आयरन या विटामिन की कमी'],
            'treatments': ['सुपारी, गुटखा और पान पूरी तरह बंद करें', 'विशेषज्ञ द्वारा सिखाए गए मुंह खोलने के व्यायाम', 'दवाएं या सख्त हिस्से में इंजेक्शन', 'कमी होने पर आयरन और विटामिन', 'गंभीर मामलों में सर्जरी', 'कैंसर के लिए जीवनभर नियमित जांच'],
            'urgency': 'आज ही सुपारी और गुटखा बंद करें, और इसी सप्ताह दंत चिकित्सक या ओरल सर्जन से मिलें।'
        }
    },

    'Ulcers': {
        'en': {
            'name': 'Mouth Ulcers (Canker Sores)',
            'emoji': '⚠️',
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
            'name': 'मुंह के छाले',
            'emoji': '⚠️',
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
            'name': 'Gingivitis (Gum Disease)',
            'emoji': '⚠️',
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
            'name': 'मसूड़ों की सूजन (जिंजिवाइटिस)',
            'emoji': '⚠️',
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
            'name': 'Dental Caries (Cavities)',
            'emoji': '⚠️',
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
            'name': 'दांतों की सड़न (कैविटी)',
            'emoji': '⚠️',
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
            'name': 'Calculus (Tartar)',
            'emoji': '📋',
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
            'name': 'कैलकुलस (टार्टर)',
            'emoji': '📋',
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
            'name': 'Tooth Discoloration',
            'emoji': '📋',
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
            'name': 'दांतों का मलिनकिरण',
            'emoji': '📋',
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
            'name': 'Hypodontia (Missing Teeth)',
            'emoji': '📋',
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
            'name': 'हाइपोडोंटिया (गायब दांत)',
            'emoji': '📋',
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
            'name': 'Healthy Mouth',
            'emoji': '✅',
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
            'name': 'स्वस्थ मुंह',
            'emoji': '✅',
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
