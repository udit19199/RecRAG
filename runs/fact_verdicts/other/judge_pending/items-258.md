Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 3 items.

=== ITEM id=bc9eba09dbd9b82b ===
Gold sentences and facts:
Sentence 0: The Eastern Coastal Plains refers to a wide stretch of landmass of India , lying between the Eastern Ghats and the Bay of Bengal . It is wider and leveled than the western coastal plains and stretches from Tamil Nadu in the south to West Bengal in the north through Andhra Pradesh and Odisha . Chilka Lake is a brackish water lake along the eastern coastal plain . It lies in the state of Odisha and stretches to the south of the Mahanadi Delta .
  Fact 0.0: The Eastern Coastal Plains refers to a wide stretch of landmass of India.
  Fact 0.1: The Eastern Coastal Plains lie between the Eastern Ghats and the Bay of Bengal.
  Fact 0.2: The Eastern Coastal Plains are wider and more level than the western coastal plains.
  Fact 0.3: The Eastern Coastal Plains stretch from Tamil Nadu in the south to West Bengal in the north.
  Fact 0.4: The Eastern Coastal Plains run through Andhra Pradesh and Odisha.
  Fact 0.5: Chilka Lake is a brackish water lake.
  Fact 0.6: Chilka Lake lies along the eastern coastal plain.
  Fact 0.7: Chilka Lake lies in the state of Odisha.
  Fact 0.8: Chilka Lake stretches to the south of the Mahanadi Delta.

Retrieved items:
<item 1>
Sub-Saharan Africa
Arabian Peninsula Najd Hejaz Tihamah Eastern Arabia South Arabia Hadhramaut Arabian Peninsula coastal fog desert Tigris -- Euphrates Mesopotamia Upper
Mesopotamia Lower Mesopotamia Sawad Nineveh plains Akkad ( region ) Babylonia Canaan Aram Eber - Nari Suhum Eastern Mediterranean Mashriq Kurdistan Levant
Southern Levant Transjordan Jordan Rift Valley Israel Levantine Sea Golan Heights Hula Valley Galilee Gilead Judea Samaria Arabah Anti-Lebanon Mountains Sinai
Peninsula Arabian Desert Syrian Desert Fertile Crescent Azerbaijan Syria Palestine Iranian Plateau Armenian Highlands Caucasus Caucasus Mountains Greater
Caucasus Lesser Caucasus North Caucasus South Caucasus Kur - Araz Lowland Lankaran Lowland Alborz Absheron Peninsula Anatolia Cilicia Cappadocia Alpide belt
South Greater India Indian subcontinent Himalayas Hindu Kush Western Ghats Eastern Ghats Ganges Basin Ganges Delta Pashtunistan Punjab Balochistan Kashmir
Kashmir Valley Pir Panjal Range Thar Desert Indus Valley Indus River Delta Indus Valley Desert Indo - Gangetic Plain Eastern coastal plains Western Coastal
Plains Meghalaya subtropical forests MENASA Lower
</item 1>

<item 2>
Eastern coastal plains
pp. 20 -- 21 . ISBN 8171725163 . Geography of India Climate Climate Climatic regions Geology Fossil Parks Geology of India Indian Plate Stones Landforms Beaches
Canals Desert Extreme points Glaciers Islands Lakes Mountains Rivers Valleys Volcanoes Waterfalls Plains Indo - Gangetic Eastern Coastal Western Coastal Regions
North India Northeast India East India South India West India Central India Subdivisions Autonomous administrative divisions States and territories Districts
Cities Towns Municipalities Environment Biogeographic classification Ecoregions Fauna Flora Forests Issues Protected Areas Wildlife This Indian location article
is a stub . You can help Wikipedia by expanding it . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Eastern_coastal_plains&oldid=812520937 ''
Categories : Plains of India Coasts of India India geography stubs Hidden categories : Articles needing additional references from May 2015 All articles needing
additional references India articles missing geocoordinate data All articles needing coordinates All stub articles Talk About Wikipedia हिन्दी Português தமிழ்
Edit links This page was last edited on 28 November 2017 , at 08 : 32 .
</item 2>

<item 3>
Agriculture in India
Crop yields vary significantly between Indian states . Some states produce two to three times more grain per acre than others . The table compares the statewide
average yields for a few major agricultural crops in India , for 2001 - 2002 . Crop Average farm yield in Bihar Average farm yield in Karnataka Average farm
yield in Punjab kilogram per hectare kilogram per hectare kilogram per hectare Wheat 2020 unknown 3880 Rice 1370 2380 3130 Pulses 610 470 820 Oil seeds 620 680
1200 Sugarcane 45510 79560 65300 Crop yields for some farms in India are within 90 % of the best achieved yields by farms in developed countries such as the
United States and in European Union . No single state of India is best in every crop . Tamil Nadu achieved highest yields in rice and sugarcane , Haryana in
wheat and coarse grains , Karnataka in cotton , Bihar in pulses , while other states do well in horticulture , aquaculture , flower and fruit plantations .
These differences in agricultural productivity are a function of local infrastructure , soil quality , micro-climates , local resources , farmer knowledge and
innovations .
</item 3>

<item 4>
Agriculture in India
Bhumivargaha , an Indian Sanskrit text , suggested to be 2500 years old , classifies agricultural land into 12 categories : urvara ( fertile ) , ushara ( barren
) , maru ( desert ) , aprahata ( fallow ) , shadvala ( grassy ) , pankikala ( muddy ) , jalaprayah ( watery ) , kachchaha ( contiguous to water ) , sharkara (
full of pebbles and pieces of limestone ) , sharkaravati ( sandy ) , nadimatruka ( watered from a river ) , and devamatruka ( rainfed ) . Some archaeologists
believe that rice was a domesticated crop along the banks of the river Ganges in the sixth millennium BC . So were species of winter cereals ( barley , oats ,
and wheat ) and legumes ( lentil and chickpea ) grown in northwest India before the sixth millennium BC .
</item 4>

<item 5>
Economy of India
Over time , traders organised themselves into associations which received state patronage . Historians Tapan Raychaudhuri and Irfan Habib claim this state
patronage for overseas trade came to an end by the thirteenth century AD , when it was largely taken over by the local Parsi , Jewish , Syrian Christian and
Muslim communities , initially on the Malabar and subsequently on the Coromandel coast . Atashgah is a temple built by Indian traders before 1745 , west of the
Caspian Sea . The inscription shown is in Sanskrit ( above ) and Persian . Other scholars suggest trading from India to West Asia and Eastern Europe was active
between the 14th and 18th centuries . During this period , Indian traders settled in Surakhani , a suburb of greater Baku , Azerbaijan . These traders built a
Hindu temple , which suggests commerce was active and prosperous for Indians by the 17th century . Further north , the Saurashtra and Bengal coasts played an
important role in maritime trade , and the Gangetic plains and the Indus valley housed several centres of river - borne commerce .
</item 5>

<item 6>
Eastern coastal plains
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 6>

<item 7>
Economy of India
-- World Bank : India Country Overview 2013 A critical problem facing India 's economy is the sharp and growing regional variations among India 's different
states and territories in terms of poverty , availability of infrastructure and socio - economic development . Six low - income states -- Assam , Chhattisgarh ,
Nagaland , Madhya Pradesh , Odisha and Uttar Pradesh -- are home to more than one - third of India 's population . Severe disparities exist among states in
terms of income , literacy rates , life expectancy and living conditions . The five - year plans , especially in the pre-liberalisation era , attempted to
reduce regional disparities by encouraging industrial development in the interior regions and distributing industries across states . The results have been
discouraging as these measures increased inefficiency and hampered effective industrial growth . The more advanced states have been better placed to benefit
from liberalisation , with well - developed infrastructure and an educated and skilled workforce , which attract the manufacturing and service sectors .
Governments of less - advanced states have tried to reduce disparities by offering tax holidays and cheap land , and focused on sectors like tourism which can
develop faster than other sectors .
</item 7>

<item 8>
Eastern coastal plains
Eastern coastal plains - Wikipedia Eastern coastal plains Jump to : navigation , search This article relies largely or entirely on a single source . Relevant
discussion may be found on the talk page . Please help improve this article by introducing citations to additional sources . ( May 2015 ) View of Fields at
Biccavolu , Eastern coastal plains , Andhra Pradesh The Eastern Coastal Plains refers to a wide stretch of landmass of India , lying between the Eastern Ghats
and the Bay of Bengal . It is wider and leveled than the western coastal plains and stretches from Tamil Nadu in the south to West Bengal in the north through
Andhra Pradesh and Odisha . Chilka Lake is a brackish water lake along the eastern coastal plain . It lies in the state of Odisha and stretches to the south of
the Mahanadi Delta . Deltas of many of India 's rivers form a major portion of these plains . The Mahanadi , Godavari , Kaveri and Krishna rivers drain these
plains . The region receives both the Northeast & Southwest monsoon rains with its annual rainfall averaging between 1,000 and 3,000 mm ( 39 and 118 in ) .
</item 8>

<item 9>
Economy of India
India receives an average annual rainfall of 1,208 millimetres ( 47.6 in ) and a total annual precipitation of 4000 billion cubic metres , with the total
utilisable water resources , including surface and groundwater , amounting to 1123 billion cubic metres . 546,820 square kilometres ( 211,130 sq mi ) of the
land area , or about 39 % of the total cultivated area , is irrigated . India 's inland water resources and marine resources provide employment to nearly six
million people in the fisheries sector . In 2010 , India had the world 's sixth - largest fishing industry . Amul Dairy Plant at Anand was a highly successful
co-operative started during the green revolution in the 1960s India exports more than 100,000 tonnes of processed cashew kernels every year . There are more
than 600 cashew processing units in Kollam alone . India is the largest producer of milk , jute and pulses , and has the world 's second - largest cattle
population with 170 million animals in 2011 .
</item 9>

<item 10>
Ring of Fire
Plateau Coromandel Coast Konkan False Divi Point Hindi Belt Ladakh Aksai Chin Gilgit - Baltistan Baltistan Shigar Valley Karakoram Saltoro Mountains Siachen
Glacier Bay of Bengal Gulf of Khambhat Gulf of Kutch Gulf of Mannar Trans - Karakoram Tract Wakhan Corridor Wakhjir Pass Lakshadweep Andaman and Nicobar Islands
Andaman Islands Nicobar Islands Maldive Islands Alpide belt Southeast Mainland Indochina Malay Peninsula Maritime Peninsular Malaysia Sunda Islands Greater
Sunda Islands Lesser Sunda Islands Indonesian Archipelago Timor New Guinea Bonis Peninsula Papuan Peninsula Huon Peninsula Huon Gulf Bird 's Head Peninsula
Gazelle Peninsula Philippine Archipelago Luzon Visayas Mindanao Leyte Gulf Gulf of Thailand East Indies Nanyang Alpide belt Asia - Pacific Tropical Asia Ring of
Fire Regions of Europe North Nordic Northwestern Scandinavia Scandinavian Peninsula Fennoscandia Baltoscandia Sápmi West Nordic Baltic Baltic Sea Gulf of
Bothnia Gulf of Finland Iceland Faroe Islands East Danubian countries Prussia Galicia Volhynia Donbass Sloboda Ukraine Sambia Peninsula Amber Coast Curonian
Spit Izyum
</item 10>

<item 11>
Renaming of cities in India
Realignment of the official Indian English name to an alternative local name ( edit ) Aside from changes to the official English spellings of local names there
have also been renaming proposals to realign the official name , hence the English name with an alternative local name . Ethnically sensitive examples include
the proposals by the Bharatiya Janata Party ( 1990 , 2001 ) to rename Ahmedabad to Karnavati and Allahabad to Prayag . These two proposals are changes from the
Muslim ( or Mughal ) name to a Hindu native name . These can be represented as a change from Urdu language to Hindi language , but since the two languages are
variants of Hindustani the proposal is effectively a cultural and ethno - religious proposal rather than a linguistic one . Adoption of name changes in India
and overseas ( edit ) Official name changes naturally take place quickly if not immediately in official government sources . Adoption may be slower among the
media in India and abroad , and among Indian authors . Important examples ( edit ) Main article : List of renamed places in India States ( edit ) Travancore -
Cochin → Kerala ( 1 November 1956 ) .
</item 11>

<item 12>
Agriculture in India
Of these , the groundwater system is the largest . Of the 160 million hectares of cultivated land in India , about 39 million hectare can be irrigated by
groundwater wells and an additional 22 million hectares by irrigation canals . In 2010 , only about 35 % of agricultural land in India was reliably irrigated .
About 2 / 3rd cultivated land in India is dependent on monsoons . The improvements in irrigation infrastructure in the last 50 years have helped India improve
food security , reduce dependence on monsoons , improve agricultural productivity and create rural job opportunities . Dams used for irrigation projects have
helped provide drinking water to a growing rural population , control flood and prevent drought - related damage to agriculture . Output ( edit ) Indian
agriculture is diverse , ranging from impoverished farm villages to developed farms using modern agricultural technologies . This image shows a farming
community in a more prosperous part of India . The changing face of Indian agriculture : formation of larger farms and adoption of wind power generation
technologies . A panoramic view of a rice , cassava and banana farm in Kerala state . A mustard farm in Rajasthan state . Amul : an integrated dairy with milk
processing plant in Gujarat state .
</item 12>

<item 13>
Geography of Nigeria
Plains rise to the north of the valleys . To the southwest of the Niger there is `` rugged '' highland , and to the southeast of the Benue hills and mountains
are found all the way to the border with Cameroon . Coastal plains are found in both the southwest and the southeast . Niger Delta ( edit ) This section needs
expansion . You can help by adding to it . ( January 2011 ) The Niger Delta is located in the southern part of Nigeria . It is one of the world 's largest
arcuate fan - shaped river deltas . The riverine area of the Niger Delta is a coastal belt of swamps bordering the Atlantic ocean . The swamps are vegetated
tidal flats formed by a reticulate pattern of interconnected meandering creeks and distributaries of the River Niger . Vegetation of the Niger Delta ( edit )
The vegetation of the Niger Delta consist mainly of forest swamps . The forest are of two types , nearest the sea is a belt of saline / brackish Mangrove swamp
separated from the sea by sand beach ridges within the mangrove swamp . Numerous sandy islands occur with fresh water vegetation .
</item 13>

<item 14>
Eastern coastal plains
The width of the plains varies between 100 and 130 km ( 62 to 80 miles ) . It is locally known as Utkal Plains in the Northern part between Cossye and
Rushikulya Rivers , Northern Circars in the Central part between Rushikulya and Krishna Rivers and , as Coromandel Coast in the Southern part from the south of
river Krishna till the Southern tip of Mainland India at Cape Comorin where it merges with the Western Coastal Plains . See also ( edit ) Western Coastal Plains
References ( edit ) Jump up ^ Sr. Bimcy ; Sr. Sisily ; Charlotte . Bibliographic information . Scholar Publishing House . pp. 20 -- 21 . ISBN 8171725163 .
</item 14>

<item 15>
Sub-Saharan Africa
Indo - Gangetic Plain Eastern coastal plains Western Coastal Plains Meghalaya subtropical forests MENASA Lower Gangetic plains moist deciduous forests
Northwestern Himalayan alpine shrub and meadows Doab Bagar tract Great Rann of Kutch Little Rann of Kutch Deccan Plateau Coromandel Coast Konkan False Divi
Point Hindi Belt Ladakh Aksai Chin Gilgit - Baltistan Baltistan Shigar Valley Karakoram Saltoro Mountains Siachen Glacier Bay of Bengal Gulf of Khambhat Gulf of
Kutch Gulf of Mannar Trans - Karakoram Tract Wakhan Corridor Wakhjir Pass Lakshadweep Andaman and Nicobar Islands Andaman Islands Nicobar Islands Maldive
Islands Alpide belt Southeast Mainland Indochina Malay Peninsula Maritime Peninsular Malaysia Sunda Islands Greater Sunda Islands Lesser Sunda Islands
Indonesian Archipelago Timor New Guinea Bonis Peninsula Papuan Peninsula Huon Peninsula Huon Gulf Bird 's Head Peninsula Gazelle Peninsula Philippine
Archipelago Luzon Visayas Mindanao Leyte Gulf Gulf of Thailand East Indies Nanyang Alpide belt Asia - Pacific Tropical Asia Ring of Fire Regions of Europe North
Nordic Northwestern Scandinavia Scandinavian Peninsula
</item 15>

<item 16>
Agriculture in India
Other crops cultivated in India 3000 to 6000 years ago , include sesame , linseed , safflower , mustards , castor , mung bean , black gram , horse gram ,
pigeonpea , field pea , grass pea ( khesari ) , fenugreek , cotton , jujube , grapes , dates , jackfruit , mango , mulberry , and black plum . Indian peasants
had also domesticated cattle , buffaloes , sheep , goats , pigs and horses thousands of years ago . According to some scientists agriculture was widespread in
the Indian peninsula , 10000 -- 3000 years ago , well beyond the fertile plains of the north .
</item 16>

<item 17>
Ring of Fire
Aram Eber - Nari Suhum Eastern Mediterranean Mashriq Kurdistan Levant Southern Levant Transjordan Jordan Rift Valley Levantine Sea Golan Heights Hula Valley
Gaza Strip West Bank Galilee Gilead Judea Samaria Arabah Anti-Lebanon Mountains Sinai Peninsula Arabian Desert Syrian Desert Fertile Crescent Azerbaijan Syria
Palestine Iranian Plateau Armenian Highlands Caucasus Caucasus Mountains Greater Caucasus Lesser Caucasus North Caucasus South Caucasus Kur - Araz Lowland
Lankaran Lowland Alborz Absheron Peninsula Anatolia Cilicia Cappadocia Alpide belt South Greater India Indian subcontinent Himalayas Hindu Kush Western Ghats
Eastern Ghats Ganges Basin Ganges Delta Pashtunistan Punjab Balochistan Kashmir Kashmir Valley Pir Panjal Range Thar Desert Indus Valley Indus River Delta Indus
Valley Desert Indo - Gangetic Plain Eastern coastal plains Western Coastal Plains Meghalaya subtropical forests MENASA Lower Gangetic plains moist deciduous
forests Northwestern Himalayan alpine shrub and meadows Doab Bagar tract Great Rann of Kutch Little Rann of Kutch Deccan Plateau Coromandel Coast Konkan False
Divi Point Hindi Belt Ladakh Aksai Chin
</item 17>

<item 18>
Agriculture in India
For example , one study reports 12 sites in the southern Indian states of Andhra Pradesh and Karnataka providing clear evidence of agriculture of pulses ( Vigna
radiata and Macrotyloma uniflorum ) , millet - grasses ( Brachiaria ramosa and Setaria verticillata ) , wheats ( Triticum dicoccum , Triticum durum / aestivum )
, barley ( Hordeum vulgare ) , hyacinth bean ( Lablab purpureus ) , pearl millet ( Pennisetum glaucum ) , finger millet ( Eleusine coracana ) , cotton (
Gossypium sp . ) , linseed ( Linum sp . ) , as well as gathered fruits of Ziziphus and two Cucurbitaceae . Some claim Indian agriculture began by 9000 BC as a
result of early cultivation of plants , and domestication of crops and animals . Settled life soon followed with implements and techniques being developed for
agriculture . Double monsoons led to two harvests being reaped in one year . Indian products soon reached trading networks and foreign crops were introduced .
</item 18>

<item 19>
Economy of India
It is upgrading its infrastructure . As of May 2014 , India had completed over 22,600 kilometres ( 14,000 mi ) of 4 - or 6 - lane highways , connecting most of
its major manufacturing , commercial and cultural centres . India 's road infrastructure carries 60 % of freight and 87 % of passenger traffic . Indian Railways
is the fourth - largest rail network in the world , with a track length of 114,500 kilometres ( 71,100 mi ) and 7,172 stations . This government - owned - and -
operated railway network carried an average of 23 million passengers a day , and over a billion tonnes of freight in 2013 . India has a coastline of 7,500
kilometres ( 4,700 mi ) with 13 major ports and 60 operational non-major ports , which together handle 95 % of the country 's external trade by volume and 70 %
by value ( most of the remainder handled by air ) . Nhava Sheva , Mumbai is the largest public port , while Mundra is the largest private sea port .
</item 19>

<item 20>
Dead Sea
Kur - Araz Lowland Lankaran Lowland Alborz Absheron Peninsula Anatolia Cilicia Cappadocia Alpide belt South Greater India Indian subcontinent Himalayas Hindu
Kush Western Ghats Eastern Ghats Ganges Basin Ganges Delta Pashtunistan Punjab Balochistan Kashmir Kashmir Valley Pir Panjal Range Thar Desert Indus Valley
Indus River Delta Indus Valley Desert Indo - Gangetic Plain Eastern coastal plains Western Coastal Plains Meghalaya subtropical forests MENASA Lower Gangetic
plains moist deciduous forests Northwestern Himalayan alpine shrub and meadows Doab Bagar tract Great Rann of Kutch Little Rann of Kutch Deccan Plateau
Coromandel Coast Konkan False Divi Point Hindi Belt Ladakh Aksai Chin Gilgit - Baltistan Baltistan Shigar Valley Karakoram Saltoro Mountains Siachen Glacier Bay
of Bengal Gulf of Khambhat Gulf of Kutch Gulf of Mannar Trans - Karakoram Tract Wakhan Corridor Wakhjir Pass Lakshadweep Andaman and Nicobar Islands Andaman
Islands Nicobar Islands Maldive Islands Alpide belt Southeast Mainland Indochina Malay Peninsula Maritime Peninsular Malaysia Sunda Islands Greater
</item 20>
=== END ITEM id=bc9eba09dbd9b82b ===

=== ITEM id=fc81b241a1e02c8b ===
Gold sentences and facts:
Sentence 0: In healthy adults , there are two normal heart sounds , often described as a lub and a dub ( or dup ) , that occur in sequence with each heartbeat . These are the first heart sound ( S ) and second heart sound ( S ) , produced by the closing of the atrioventricular valves and semilunar valves , respectively . In addition to these normal sounds , a variety of other sounds may be present including heart murmurs , adventitious sounds , and gallop rhythms S and S .
  Fact 0.0: In healthy adults there are two normal heart sounds.
  Fact 0.1: The two normal heart sounds are often described as a lub and a dub (or dup).
  Fact 0.2: The two normal heart sounds occur in sequence with each heartbeat.
  Fact 0.3: The first heart sound (S) is produced by the closing of the atrioventricular valves.
  Fact 0.4: The second heart sound (S) is produced by the closing of the semilunar valves.
  Fact 0.5: The closing of the atrioventricular valves and the semilunar valves produces the first and second heart sounds, respectively.
  Fact 0.6: In addition to the normal sounds, a variety of other sounds may be present.
  Fact 0.7: The other sounds that may be present include heart murmurs, adventitious sounds, and gallop rhythms labeled S and S.

Retrieved items:
<item 1>
Heart sounds
Aortic blood flow quickly reverses back toward the left ventricle , catching the pocket - like cusps of the aortic valve , and is stopped by aortic valve
closure . Similarly , as the pressure in the right ventricle falls below the pressure in the pulmonary artery , the pulmonary valve closes . The S sound results
from reverberation within the blood associated with the sudden block of flow reversal . Splitting of S2 , also known as physiological split , normally occurs
during inhalation because the decrease in intrathoracic pressure increases the time needed for pulmonary pressure to exceed that of the right ventricular
pressure . A widely split S2 can be associated with several different cardiovascular conditions , including left bundle branch block , pulmonary stenosis , and
atrial septal defect . Extra heart sounds ( edit ) The rarer extra heart sounds form gallop rhythms and are heard in both normal and abnormal situations .
</item 1>

<item 2>
Heart sounds
Murmurs may be physiological ( benign ) or pathological ( abnormal ) . Abnormal murmurs can be caused by stenosis restricting the opening of a heart valve ,
resulting in turbulence as blood flows through it . Abnormal murmurs may also occur with valvular insufficiency ( regurgitation ) , which allows backflow of
blood when the incompetent valve closes with only partial effectiveness . Different murmurs are audible in different parts of the cardiac cycle , depending on
the cause of the murmur . Contents ( hide ) 1 Primary heart sounds 2 Extra heart sounds 3 Murmurs 3.1 Effects of breathing 3.2 Interventions that change murmurs
4 Other abnormal sounds 5 Surface anatomy 6 Recording heart sounds 7 See also 8 Notes and references 9 External links Primary heart sounds ( edit ) Normal heart
sounds are associated with heart valves closing : S ( edit ) The first heart sound , or S , forms the `` lub '' of `` lub - dub '' and is composed of components
M ( mitral valve closure ) and T ( tricuspid valve closure ) . Normally M precedes T slightly .
</item 2>

<item 3>
Heart sounds
L.V. Left ventricle . P.A. Pulmonary artery . R.A. Right atrium . R.V. Right ventricle . V.S. Ventricular septum . Heart sounds are the noises generated by the
beating heart and the resultant flow of blood through it . Specifically , the sounds reflect the turbulence created when the heart valves snap shut . In cardiac
auscultation , an examiner may use a stethoscope to listen for these unique and distinct sounds that provide important auditory data regarding the condition of
the heart . In healthy adults , there are two normal heart sounds , often described as a lub and a dub ( or dup ) , that occur in sequence with each heartbeat .
These are the first heart sound ( S ) and second heart sound ( S ) , produced by the closing of the atrioventricular valves and semilunar valves , respectively
. In addition to these normal sounds , a variety of other sounds may be present including heart murmurs , adventitious sounds , and gallop rhythms S and S .
Heart murmurs are generated by turbulent flow of blood , which may occur inside or outside the heart .
</item 3>

<item 4>
Heart sounds
law Cardiac function curve Venous return curve Wiggers diagram Pressure volume diagram Ultrasound Fractional shortening = ( End - diastolic dimension End -
systolic dimension ) / End - diastolic dimension Aortic valve area calculation Ejection fraction Cardiac index Heart rate Cardiac pacemaker Chronotropic ( Heart
rate ) Dromotropic ( Conduction velocity ) Inotropic ( Contractility ) Bathmotropic ( Excitability ) Lusitropic ( Relaxation ) Conduction Conduction system
Cardiac electrophysiology Action potential cardiac atrial ventricular Effective refractory period Pacemaker potential Electrocardiography P wave PR interval QRS
complex QT interval ST segment T wave U wave Hexaxial reference system Chamber pressure Central venous Right atrial ventricular pulmonary artery wedge Left
atrial ventricular Aortic Other Ventricular remodeling Vascular system / Hemodynamics Blood flow Compliance Vascular resistance Pulse Perfusion Blood pressure
Pulse pressure Systolic Diastolic Mean arterial pressure Jugular venous pressure Portal venous pressure Regulation of BP Baroreflex Kinin -- kallikrein system
Renin -- angiotensin system Vasoconstrictors Vasodilators Autoregulation Myogenic mechanism Tubuloglomerular feedback
</item 4>

<item 5>
Heart sounds
At rapid heart rates , S3 and S4 may merge to produce a summation gallop , sometimes referred to as S7 . Atrial contraction must be present for production of an
S4 . It is absent in atrial fibrillation and in other rhythms in which atrial contraction does not precede ventricular contraction . Murmurs ( edit )
Auscultogram from normal and abnormal heart sounds . Heart murmurs are produced as a result of turbulent flow of blood strong enough to produce audible noise .
They are usually heard as a whooshing sound . The term murmur only refers to a sound believed to originate within blood flow through or near the heart ; rapid
blood velocity is necessary to produce a murmur . Most heart problems do not produce any murmur and most valve problems also do not produce an audible murmur .
Murmurs can be heard in many situations in adults without major congenital heart abnormalities : Regurgitation through the mitral valve is by far the most
commonly heard murmur , producing a pansystolic / holosystolic murmur which is sometimes fairly loud to a practiced ear , even though the volume of regurgitant
blood flow may be quite small .
</item 5>

<item 6>
Heart sounds
Therefore , left - sided murmurs generally decrease in intensity during inhalation . Increasing venous blood return to the right side of the heart by raising a
patient 's legs to a 45 - degree while lying supine produces similar effect which occurs during inhalation . Inhalation can also produce a non-pathological
split S2 which will be heard upon auscultation . With exhalation , the opposite haemodynamic changes occur : left - sided murmurs generally increase in
intensity with exhalation . Interventions that change murmurs ( edit ) Main article : Heart murmur There are a number of interventions that can be performed
that alter the intensity and characteristics of abnormal heart sounds . These interventions can differentiate the different heart sounds to more effectively
obtain a diagnosis of the cardiac anomaly that causes the heart sound . Other abnormal sounds ( edit ) Clicks -- Heart clicks are short , high - pitched sounds
that can be appreciated with modern non-invasive imaging techniques . Rubs -- The pericardial friction rub can be heard in pericarditis , an inflammation of the
pericardium , the sac surrounding the heart .
</item 6>

<item 7>
Heart sounds
Phalen maneuver ) Shoulder ( Adson 's sign ) GALS screen Neurological Mental state Mini -- mental state examination Cranial nerve examination Upper limb
neurological examination Neonatal Apgar score Ballard Maturational Assessment Gynecological Well - woman examination Vaginal examination Breast examination
Cervical motion tenderness Assessment and plan Medical diagnosis Differential diagnosis Symptoms and signs relating to the cardiovascular system ( R00 -- R03 ,
785 ) Chest pain Referred pain Angina Aerophagia Auscultation Heart sounds Split S2 S3 S4 Gallop rhythm Heart murmur Systolic Diastolic Continuous Pericardial
friction rub Heart click Bruit carotid Pulse Tachycardia Bradycardia Pulsus tardus et parvus Pulsus paradoxus doubled Pulsus bisferiens Dicrotic pulse Pulsus
bigeminus Pulsus alternans Pulse deficit Vascular disease Gangrene Other Palpitations Apex beat Cœur en sabot Jugular venous pressure Cannon A waves Hyperaemia
Shock Cardiogenic Hypovolemic Distributive Septic Neurogenic Retrieved from `` https://en.wikipedia.org/w/index.
</item 7>

<item 8>
Heart sounds
S3 can be a normal finding in young patients but is generally pathologic over the age of 40 . The most common cause of pathologic S3 is congestive heart failure
. Main article : Fourth heart sound S4 when audible in an adult is called a presystolic gallop or atrial gallop . This gallop is produced by the sound of blood
being forced into a stiff or hypertrophic ventricle . `` ta - lub - dub '' or `` a-stiff - wall '' It is a sign of a pathologic state , usually a failing or
hypertrophic left ventricle , as in systemic hypertension , severe valvular aortic stenosis , and hypertrophic cardiomyopathy . The sound occurs just after
atrial contraction at the end of diastole and immediately before S1 , producing a rhythm sometimes referred to as the `` Tennessee '' gallop where S4 represents
the `` Ten - '' syllable . It is best heard at the cardiac apex with the patient in the left lateral decubitus position and holding his breath . The combined
presence of S3 and S4 is a quadruple gallop , also known as the `` Hello - Goodbye '' gallop .
</item 8>

<item 9>
Heart sounds
Normally M precedes T slightly . It is caused by the closure of the atrioventricular valves , i.e. tricuspid and mitral ( bicuspid ) , at the beginning of
ventricular contraction , or systole . When the ventricles begin to contract , so do the papillary muscles in each ventricle . The papillary muscles are
attached to the cusps or leaflets of the tricuspid and mitral valves via chordae tendineae ( heart strings ) . When the papillary muscles contract , the chordae
tendineae become tense and thereby prevent the backflow of blood into the lower pressure environment of the atria . The chordae tendineae act a bit like the
strings on a parachute , and allow the leaflets of the valve to balloon up into the atria slightly , but not so much as to evert the cusp edges and allow back
flow of blood . It is the pressure created from ventricular contraction that closes the valve , not the papillary muscles themselves . The contraction of the
ventricle begins just prior to AV valves closing and prior to the semilunar valves opening .
</item 9>

<item 10>
Heart sounds
Other audible murmurs are associated with abnormal openings between the left ventricle and right heart or from the aortic or pulmonary arteries back into a
lower pressure heart chamber . Gradations of Murmurs ( Defined based on use of an acoustic , not a high - fidelity amplified electronic stethoscope ) Grade
Description Grade 1 Very faint , heard only after listener has `` tuned in '' ; may not be heard in all positions . Only heard if the patient `` bears down ''
or performs the Valsalva maneuver . Grade 2 Quiet , but heard immediately after placing the stethoscope on the chest . Grade 3 Moderately loud . Grade 4 Loud ,
with palpable thrill ( a tremor or vibration felt on palpation ) Grade 5 Very loud , with thrill . May be heard when stethoscope is partly off the chest . Grade
6 Very loud , with thrill . May be heard with stethoscope entirely off the chest . Though several different cardiac conditions can cause heart murmurs , the
murmurs can change markedly with the severity of the cardiac disease .
</item 10>

<item 11>
Heart sounds
wikipedia.org/w/index.php?title=Heart_sounds&oldid=830133817 '' Categories : Cardiology Audible medical signs Symptoms and signs : Cardiac Hidden categories :
Articles with hAudio microformats Talk Contents About Wikipedia Български Català Čeština Deutsch Eesti Español Euskara فارسی 한국어 Hrvatski Bahasa Indonesia
Italiano עברית Basa Jawa Nederlands Norsk nynorsk Português Svenska ไทย 中文 12 more Edit links This page was last edited on 12 March 2018 , at 23 : 20 . Text is
available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 11>

<item 12>
Heart sounds
Heart sounds - wikipedia Heart sounds Jump to : navigation , search Normal heart sounds Normal heart sounds as heard with a stethoscope Problems playing this
file ? See media help . 72 BPM Heart sound Front of thorax , showing surface relations of bones , lungs ( purple ) , pleura ( blue ) , and heart ( red outline )
. The locations of best auscultation for each heart valve are labeled with `` M '' , `` T '' , `` A '' , and `` P '' . First heart sound : caused by
atrioventricular valves - Mitral ( M ) and Tricuspid ( T ) . Second heart sound caused by semilunar valves -- Aortic ( A ) and Pulmonary / Pulmonic ( P ) .
Diagram showing relations of opened heart to front of thoracic wall . Ant . Anterior segment of tricuspid valve . A O. Aorta . A.P. Anterior papillary muscle .
In . Innominate artery . L.C.C. Left common carotid artery . L.S. Left subclavian artery . L.V. Left ventricle . P.A. Pulmonary artery .
</item 12>

<item 13>
Heart sounds
The sudden tensing of the chordae tendineae and the squeezing of the ventricles against closed semilunar valves , sends blood rushing back toward the atria ,
and the parachute - like valves catch the rush of blood in their leaflets causing the valve to snap shut . The S1 sound results from reverberation within the
blood associated with the sudden block of flow reversal by the valves . The delay of T1 even more than normally causes the split S1 which is heard in a right
bundle branch blockage . The second heart sound , or S , forms the `` dub '' of `` lub - dub '' and is composed of components A ( aortic valve closure ) and P (
pulmonary valve closure ) . Normally A precedes P especially during inspiration where a split of S can be heard . It is caused by the closure of the semilunar
valves ( the aortic valve and pulmonary valve ) at the end of ventricular systole and the beginning of ventricular diastole . As the left ventricle empties ,
its pressure falls below the pressure in the aorta .
</item 13>

<item 14>
Heart sounds
Yet , though obvious using echocardiography visualization , probably about 20 % of cases of mitral regurgitation do not produce an audible murmur . Stenosis of
the aortic valve is typically the next most common heart murmur , a systolic ejection murmur . This is more common in older adults or in those individuals
having a two - leaflet , not a three - leaflet , aortic valve . Regurgitation through the aortic valve , if marked , is sometimes audible to a practiced ear
with a high quality , especially electronically amplified , stethoscope . Generally , this is a very rarely heard murmur , even though aortic valve
regurgitation is not so rare . Aortic regurgitation , though obvious using echocardiography visualization , usually does not produce an audible murmur .
Stenosis of the mitral valve , if severe , also rarely produces an audible , low frequency soft rumbling murmur , best recognized by a practiced ear using a
high quality , especially electronically amplified , stethoscope .
</item 14>

<item 15>
Heart sounds
The reason the third heart sound does not occur until the middle third of diastole is probably that during the early part of diastole , the ventricles are not
filled sufficiently to create enough tension for reverberation . It may also be a result of tensing of the chordae tendineae during rapid filling and expansion
of the ventricle . In other words , an S3 heart sound indicates increased volume of blood within the ventricle . An S3 heart sound is best heard with the bell -
side of the stethoscope ( used for lower frequency sounds ) . A left - sided S3 is best heard in the left lateral decubitus position and at the apex of the
heart , which is normally located in the 5th left intercostal space at the midclavicular line . A right - sided S3 is best heard at the lower - left sternal
border . The way to distinguish between a left and right - sided S3 is to observe whether it increases in intensity with inhalation or exhalation . A right -
sided S3 will increase on inhalation , while a left - sided S3 will increase on exhalation .
</item 15>

<item 16>
Heart sounds
Aortic valve ( to aorta ) right second intercostal space upper right sternal border Pulmonary valve ( to pulmonary trunk ) left second intercostal space upper
left sternal border Erb 's point Left third intercostal space left sternal border Tricuspid valve ( to right ventricle ) left fourth , fifth intercostal spaces
lower left sternal border Mitral valve ( to left ventricle ) left fifth intercostal space left midclavicular line Recording heart sounds ( edit ) Using
electronic stethoscopes , it is possible to record heart sounds via direct output to an external recording device , such as a laptop or MP3 recorder . The same
connection can be used to listen to the previously recorded auscultation through the stethoscope headphones , allowing for more detailed study of murmurs and
other heart sounds , for general research as well as evaluation of a particular patient 's condition .
</item 16>

<item 17>
Heart sounds
See also ( edit ) Pulse Physical examination Precordial examination Benign pediatric heart murmur Iambic pentameter , a metre in poetry which follows a similar
rhythm to the human heartbeat Pulsatile tinnitus - hearing a heartbeat sound in one or both ears Notes and references ( edit ) Jump up ^
https://depts.washington.edu/physdx/heart/tech2.html Jump up ^ https://depts.washington.edu/physdx/heart/tech2.html Jump up ^ `` thrill '' . Medline Plus
Medical Dictionary . Jump up ^ Bernstein , Lenny ( 2016 - 01 - 02 ) , `` Heart doctors are listening for clues to the future of their stethoscopes '' ,
Washington Post . External links ( edit ) University of Michigan Heart Sound and Murmur Library . Auscultation Assistant . UCLA Heart Sounds - Heart Murmurs .
practicalclinicalskills.com Physiology of the cardiovascular system Heart Cardiac output Cardiac cycle Cardiac output Heart rate Stroke volume Stroke volume End
- diastolic volume End - systolic volume Afterload Preload Frank -- Starling law Cardiac function curve Venous return curve Wiggers diagram Pressure volume
diagram Ultrasound Fractional
</item 17>

<item 18>
Heart sounds
Vasodilators Autoregulation Myogenic mechanism Tubuloglomerular feedback Cerebral autoregulation Paraganglia Aortic body Carotid body Glomus cell Medical
examination and history taking Medical history Chief complaint History of the present illness Systems review Nursing assessment Allergies Medications Past
medical history Surgical history Family history Social history Psychiatric history Progress notes Mnemonics SAMPLE OPQRST SOAP COASTMAP Physical examination
General / IPPA Inspection Auscultation Palpation Percussion Vital signs Temperature Heart rate Blood pressure Respiratory rate HEENT Oral mucosa TM Eyes (
Ophthalmoscopy , Swinging - flashlight test ) Hearing ( Weber , Rinne ) Respiratory Respiratory sounds Cyanosis Clubbing Cardiovascular Precordial examination
Peripheral vascular examination Heart sounds Other Jugular venous pressure Abdominojugular test Carotid bruit Ankle - brachial pressure index Abdominal
Digestive Liver span Rectal Murphy 's sign Bowel sounds Urinary Murphy 's punch sign Extremities / Joint Back ( Straight leg raise ) Knee ( McMurray test ) Hip
Wrist ( Tinel sign ,
</item 18>

<item 19>
Heart sounds
Main article : Third heart sound Rarely , there may be a third heart sound also called a protodiastolic gallop , ventricular gallop , or informally the ``
Kentucky '' gallop as an onomatopoeic reference to the rhythm and stress of S1 followed by S2 and S3 together ( S1 = Ken ; S2 = tuck ; S3 = y ) . `` lub - dub -
ta '' or `` slosh - ing - in '' If new , indicates heart failure or volume overload . It occurs at the beginning of diastole after S2 and is lower in pitch than
S1 or S2 as it is not of valvular origin . The third heart sound is benign in youth , some trained athletes , and sometimes in pregnancy but if it re-emerges
later in life it may signal cardiac problems , such as a failing left ventricle as in dilated congestive heart failure ( CHF ) . S3 is thought to be caused by
the oscillation of blood back and forth between the walls of the ventricles initiated by blood rushing in from the atria .
</item 19>

<item 20>
Heart sounds
This is a characteristic scratching , creaking , high - pitched sound emanating from the rubbing of both layers of inflamed pericardium . It is the loudest in
systole , but can often be heard at the beginning and at the end of diastole . It is very dependent on body position and breathing , and changes from hour to
hour . Surface anatomy ( edit ) The aortic area , pulmonic area , tricuspid area and mitral area are areas on the surface of the chest where the heart is
auscultated . Heart sounds result from reverberation within the blood associated with the sudden block of flow reversal by the valves closing . Because of this
, auscultation to determine function of a valve is usually not performed at the position of the valve , but at the position to where the sound waves reverberate
.
</item 20>
=== END ITEM id=fc81b241a1e02c8b ===

=== ITEM id=2b6b8b72aaf53311 ===
Gold sentences and facts:
Sentence 0:  Born in Des Moines, Iowa, Watkins rose to fame in the early 1990s as a member of the girl-group TLC.
  Fact 0.0: Watkins was born in Des Moines, Iowa.
  Fact 0.1: Watkins rose to fame in the early 1990s.
  Fact 0.2: Watkins rose to fame as a member of the girl-group TLC.
Sentence 1:  She is best known as the former main vocalist and member of South Korean girl group T-ara.
  Fact 1.0: Watkins is best known as the former main vocalist of the South Korean girl group T-ara.
  Fact 1.1: Watkins is best known as the former member of the South Korean girl group T-ara.

Retrieved items:
<item 1>
I Told You So (Karmin song)
"I Told You So" is a song by American recording duo Karmin, taken from their debut EP "Hello".

 It was written by band members Amy Heidemann and Nick Noonan, as well as Elite and producer John "Jon Jon Traxx" Webb, Jr.

 The song features a primary hip hop influence, as well as elements of rock, electronica and ska.

 The song debuted live on "Saturday Night Live" on February 11, 2012.

 Heidemann and Noonan first performed a live acoustic snippet of the song on Elvis Duran and the Morning Show prior to their SNL appearance.

 "I Told You So" is said to pay homage to Chris Brown's "Look at Me Now", a song they covered on YouTube that brought them to fame.
</item 1>

<item 2>
TLC (group)
TLC is an American girl group whose original line-up consisted of Tionne "T-Boz" Watkins, Lisa "Left Eye" Lopes and Rozonda "Chilli" Thomas.

 Formed in Atlanta, Georgia in 1990, the group was very successful during the 1990s despite numerous spats with the law, each other, and the group's record
label and management.

 They scored nine top-ten hits on the "Billboard" Hot 100, including four number-one singles "Creep", "Waterfalls", "No Scrubs", and "Unpretty".

 The group also recorded four multi-platinum albums, including "CrazySexyCool" (1994) which still remains the only album by a female group to receive a diamond
certification from the Recording Industry Association of America (RIAA).

 TLC also became the first R&B group in history to receive Million certification from the Recording Industry Association of Japan (RIAJ) for "FanMail" (1999).
</item 2>

<item 3>
Sonya Yoncheva
Sonya Yoncheva (Bulgarian: Соня Йончева, born 25 December 1981) is a Bulgarian operatic soprano.
</item 3>

<item 4>
Noah Cyrus
Noah Lindsey Cyrus (born January 8, 2000) is an American actress and singer.

 She voiced the title role in the English version of the 2009 animated feature film "Ponyo".

 In 2016, she released her debut single "Make Me (Cry)", featuring vocals from Labrinth.

 Her debut album is set to be released in late 2017.

 She is the youngest daughter of Tish Cyrus and Billy Ray Cyrus and the younger sister of Miley Cyrus and Trace Cyrus.
</item 4>

<item 5>
Rain (Taeyeon song)
"Rain" is a song by South Korean singer Kim Tae-yeon, a member of the South Korean girl group Girls' Generation.

 It was released digitally by S.M. Entertainment on February 3, 2016.
</item 5>

<item 6>
St. Beauty
St. Beauty is an American music group composed of two singers, Alexe Belle and Isis Valentino.

 The duo is affiliated with a larger artistic collective called Wondaland Art Society, a group of musicians that also includes Janelle Monáe, Jidenna, Roman
GianArthur, and Deep Cotton.

 Both the duo and the collective are based in Atlanta, Georgia.
</item 6>

<item 7>
*Girl 6* (1996), Spike Lee’s comedy-drama about a phone-sex operator, stars Theresa Randle and was written by Suzan-Lori Parks. It was Lee’s first film without
his own screenplay, features an all-Prince soundtrack, and screened at Cannes; Quentin Tarantino and Ron Silver cameo. Other profiles cover Issa Rae, creator of
*Awkward Black Girl* and a platform for creators of color; *Family Matters* actress Jaimee Foxworth;
</item 7>

<item 8>
Way Back (TLC song)
"Way Back" is a song by American girl group TLC, featuring Snoop Dogg, from their fifth studio album, "TLC" (2017).

 It was released as the lead single on April 14, 2017, by newly formed label 852 Musiq and UK-based independent record company Cooking Vinyl.

 The song was written by group member Tionne Watkins and James Abrahart and was produced by D'Mile.
</item 8>

<item 9>
Girl Talk (TLC song)
"Girl Talk" is a song by American group TLC.

 It was written by band members Lisa Lopes and Tionne Watkins along with Anita McLoud, Edmund "Eddie Hustle" Clement, and Kandi Burruss for the group's fourth
studio album, "3D" (2002).

 Featuring production by Hustle, it was released as the album's lead single in September 2002, along with a previously unreleased song "Get Away".

 While the song contains vocals by Lisa Lopes, the music video for "Girl Talk" marked the band's first release without Lopes, following her death in April of
the same year.
</item 9>

<item 10>
Tionne Watkins
Tionne Tenese Watkins (born April 26, 1970), better known by her stage name T-Boz, is an American singer, songwriter, actress, author, and executive producer.

 Born in Des Moines, Iowa, Watkins rose to fame in the early 1990s as a member of the girl-group TLC.

 She has won four Grammy Awards for her work with TLC.
</item 10>

<item 11>
Nat and Alex Wolff
Nat and Alex Wolff are an American pop music duo from New York, New York, consisting of brothers Nat and Alex Wolff.

 The siblings are known for their work on the Nickelodeon television series "The Naked Brothers Band", which was created and produced by their mother, actress
Polly Draper.

 It was adapted from the mockumentary film that Draper wrote and directed.

 The duo's initial teen pop boy band called "The Naked Brothers Band" was depicted as part of its participation in their Nickelodeon series that aired from 2007
to 2009.

 They have released four full-length albums and have been nominated for several awards.
</item 11>

<item 12>
R U the Girl
R U the Girl (also known as R U the Girl with T-Boz and Chilli) is an American reality series that aired on UPN in 2005.

 The series featured Tionne "T-Boz" Watkins and Rozonda "Chilli" Thomas, the remaining members of the all-girl R&B group TLC whose former member, Lisa "Left
Eye" Lopes, died in a car crash in Honduras on April 25, 2002.

 Initially promoted as a contest to permanently replace Lopes 3 years after her death by TLC themselves, both Watkins and Thomas admitted that the winner of the
contest would not be joining TLC full-time and would not be a full-time replacement member; the winner would only provide guest vocals on a new single by the
duo.
</item 12>

<item 13>
As One (musical duo)
As One () is a South Korean R&B duo consisting of Korean-American singers Lee Min-young (known as Lee Min) and Chae Da-hee (known as Crystal).

 They are signed to record label Brand New Music.
</item 13>

<item 14>
Kim Tae-yeon
Kim Tae-yeon (born March 9, 1989), referred to as Taeyeon, is a South Korean singer.

 She had been a trainee at S.M. Entertainment's Starlight Academy during her middle school years before debuting as a member of the agency's girl group, Girls'
Generation, in 2007.

 Since then, she has risen to prominence due to the group's success on the Asian music scene and further participated in the agency's projects Girls'
Generation-TTS and SM the Ballad.

 Aside from group activities, she has also recorded songs for various television dramas and movies.
</item 14>

<item 15>
Tasha Smith
Tasha Smith (born February 28, 1971) is an American actress, comedian and model.

 She has appeared in numerous movies and television shows, most notably as Angela Williams in the Tyler Perry films "Why Did I Get Married?

" (2007), "Why Did I Get Married Too?

" (2010), and on the television series based on movies, "For Better or Worse" (2011–present).
</item 15>

<item 16>
Kim Tae-yeon discography
Apart from soundtrack recordings, Taeyeon has also recorded duets with other artists, most notably "Like a Star" with The One and "Different" with Kim Bum-soo,
which peaked at numbers one and two on the Gaon Digital Chart, respectively.
</item 16>

<item 17>
Kim Tae-yeon discography
Kim Tae-yeon, better known by the mononym Taeyeon, is a South Korean singer.

 Her discography consists of one studio album, two extended plays (EPs), twenty singles (including four as featured artist), and three promotional singles.

 She debuted as a member of South Korean girl group Girls' Generation in August 2007 and initially gained some popularity as a singer upon recording soundtrack
songs "If" for "Hong Gil Dong" and "Can You Hear Me" for "Beethoven Virus" (2008).

 She subsequently established herself as one of the most renowned vocalist on the South Korean music scene with further soundtrack recordings, notably "I Love
You" for "" (2010), "Missing You like Crazy" for "The King 2 Hearts", "Closer" for "To the Beautiful You" (2012), and "And One" for "That Winter, the Wind
Blows" (2013), all of which managed to enter the top ten of South Korea's Gaon Digital Chart.
</item 17>

<item 18>
Lisa Lopes
Lisa Nicole Lopes (May 27, 1971 – April 25, 2002), better known by her stage name Left Eye, was an American hip hop singer, rapper, actress, songwriter and
producer.

 She rose to fame in the early 1990s as one-third of the girl group TLC, alongside Tionne "T-Boz" Watkins and Rozonda "Chilli" Thomas.

 Besides rapping and singing background vocals on TLC recordings, Lopes was one of the creative forces behind the group.

 She received more cowriting credits than the other members.

 She also designed the outfits and stage for the group and brought concepts to the group image, album titles, artworks and music videos.

 Through her work with TLC, Lopes won four Grammy Awards.
</item 18>

<item 19>
Kim Tae-yeon (actress)
Kim Tae-yeon (born January 3, 1976) is a South Korean actress.

 She began her entertainment career as a model, winning Model Line's 40th Fashion Model contest in 1996 and the Pantene Model contest sponsored by Ford Models
in 2000.

 Kim made her film debut in the highly controversial film "Lies" in 1999.
</item 19>

<item 20>
Park So-yeon (singer)
Park So-yeon (born October 5, 1987), better known mononymously as Soyeon, is a South Korean singer and actress.

 She is best known as the former main vocalist and member of South Korean girl group T-ara.
</item 20>
=== END ITEM id=2b6b8b72aaf53311 ===
