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

This file has 4 items.

=== ITEM id=9583264712d6ed60 ===
Gold sentences and facts:
Sentence 0: The Eastern Coastal Plains refers to a wide stretch of landmass of India , lying between the Eastern Ghats and the Bay of Bengal . It is wider and leveled than the western coastal plains and stretches from Tamil Nadu in the south to West Bengal in the north through Andhra Pradesh and Odisha . Chilka Lake is a brackish water lake along the eastern coastal plain . It lies in the state of Odisha and stretches to the south of the Mahanadi Delta .
  Fact 0.0: The Eastern Coastal Plains refers to a wide stretch of landmass of India.
  Fact 0.1: The Eastern Coastal Plains lie between the Eastern Ghats and the Bay of Bengal.
  Fact 0.2: The Eastern Coastal Plains are wider and more leveled than the western coastal plains.
  Fact 0.3: The Eastern Coastal Plains stretch from Tamil Nadu in the south to West Bengal in the north.
  Fact 0.4: The Eastern Coastal Plains stretch through Andhra Pradesh and Odisha.
  Fact 0.5: Chilka Lake is a brackish water lake along the eastern coastal plain.
  Fact 0.6: Chilka Lake lies in the state of Odisha.
  Fact 0.7: Chilka Lake stretches to the south of the Mahanadi Delta.
Sentence 1: It is locally known as Utkal Plains in the Northern part between Cossye and Rushikulya Rivers , Northern Circars in the Central part between Rushikulya and Krishna Rivers and , as Coromandel Coast in the Southern part from the south of river Krishna till the Southern tip of Mainland India at Cape Comorin where it merges with the Western Coastal Plains .
  Fact 1.0: The Eastern Coastal Plains are locally known as Utkal Plains in the northern part between the Cossye and Rushikulya Rivers.
  Fact 1.1: The Eastern Coastal Plains are known as Northern Circars in the central part between the Rushikulya and Krishna Rivers.
  Fact 1.2: The Eastern Coastal Plains are known as Coromandel Coast in the southern part from the south of the river Krishna to the southern tip of mainland India at Cape Comorin.
  Fact 1.3: The Coromandel Coast merges with the Western Coastal Plains at Cape Comorin.

Retrieved items:
<item 1>
Economy of India
Over time , traders organised themselves into associations which received state patronage . Historians Tapan Raychaudhuri and Irfan Habib claim this state
patronage for overseas trade came to an end by the thirteenth century AD , when it was largely taken over by the local Parsi , Jewish , Syrian Christian and
Muslim communities , initially on the Malabar and subsequently on the Coromandel coast . Atashgah is a temple built by Indian traders before 1745 , west of the
Caspian Sea . The inscription shown is in Sanskrit ( above ) and Persian . Other scholars suggest trading from India to West Asia and Eastern Europe was active
between the 14th and 18th centuries . During this period , Indian traders settled in Surakhani , a suburb of greater Baku , Azerbaijan . These traders built a
Hindu temple , which suggests commerce was active and prosperous for Indians by the 17th century . Further north , the Saurashtra and Bengal coasts played an
important role in maritime trade , and the Gangetic plains and the Indus valley housed several centres of river - borne commerce .
</item 1>

<item 2>
Eastern coastal plains
The width of the plains varies between 100 and 130 km ( 62 to 80 miles ) . It is locally known as Utkal Plains in the Northern part between Cossye and
Rushikulya Rivers , Northern Circars in the Central part between Rushikulya and Krishna Rivers and , as Coromandel Coast in the Southern part from the south of
river Krishna till the Southern tip of Mainland India at Cape Comorin where it merges with the Western Coastal Plains . See also ( edit ) Western Coastal Plains
References ( edit ) Jump up ^ Sr. Bimcy ; Sr. Sisily ; Charlotte . Bibliographic information . Scholar Publishing House . pp. 20 -- 21 . ISBN 8171725163 .
</item 2>

<item 3>
Ring of Fire
Aram Eber - Nari Suhum Eastern Mediterranean Mashriq Kurdistan Levant Southern Levant Transjordan Jordan Rift Valley Levantine Sea Golan Heights Hula Valley
Gaza Strip West Bank Galilee Gilead Judea Samaria Arabah Anti-Lebanon Mountains Sinai Peninsula Arabian Desert Syrian Desert Fertile Crescent Azerbaijan Syria
Palestine Iranian Plateau Armenian Highlands Caucasus Caucasus Mountains Greater Caucasus Lesser Caucasus North Caucasus South Caucasus Kur - Araz Lowland
Lankaran Lowland Alborz Absheron Peninsula Anatolia Cilicia Cappadocia Alpide belt South Greater India Indian subcontinent Himalayas Hindu Kush Western Ghats
Eastern Ghats Ganges Basin Ganges Delta Pashtunistan Punjab Balochistan Kashmir Kashmir Valley Pir Panjal Range Thar Desert Indus Valley Indus River Delta Indus
Valley Desert Indo - Gangetic Plain Eastern coastal plains Western Coastal Plains Meghalaya subtropical forests MENASA Lower Gangetic plains moist deciduous
forests Northwestern Himalayan alpine shrub and meadows Doab Bagar tract Great Rann of Kutch Little Rann of Kutch Deccan Plateau Coromandel Coast Konkan False
Divi Point Hindi Belt Ladakh Aksai Chin
</item 3>

<item 4>
Renaming of cities in India
Realignment of the official Indian English name to an alternative local name ( edit ) Aside from changes to the official English spellings of local names there
have also been renaming proposals to realign the official name , hence the English name with an alternative local name . Ethnically sensitive examples include
the proposals by the Bharatiya Janata Party ( 1990 , 2001 ) to rename Ahmedabad to Karnavati and Allahabad to Prayag . These two proposals are changes from the
Muslim ( or Mughal ) name to a Hindu native name . These can be represented as a change from Urdu language to Hindi language , but since the two languages are
variants of Hindustani the proposal is effectively a cultural and ethno - religious proposal rather than a linguistic one . Adoption of name changes in India
and overseas ( edit ) Official name changes naturally take place quickly if not immediately in official government sources . Adoption may be slower among the
media in India and abroad , and among Indian authors . Important examples ( edit ) Main article : List of renamed places in India States ( edit ) Travancore -
Cochin → Kerala ( 1 November 1956 ) .
</item 4>

<item 5>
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
</item 5>

<item 6>
Economy of India
It is upgrading its infrastructure . As of May 2014 , India had completed over 22,600 kilometres ( 14,000 mi ) of 4 - or 6 - lane highways , connecting most of
its major manufacturing , commercial and cultural centres . India 's road infrastructure carries 60 % of freight and 87 % of passenger traffic . Indian Railways
is the fourth - largest rail network in the world , with a track length of 114,500 kilometres ( 71,100 mi ) and 7,172 stations . This government - owned - and -
operated railway network carried an average of 23 million passengers a day , and over a billion tonnes of freight in 2013 . India has a coastline of 7,500
kilometres ( 4,700 mi ) with 13 major ports and 60 operational non-major ports , which together handle 95 % of the country 's external trade by volume and 70 %
by value ( most of the remainder handled by air ) . Nhava Sheva , Mumbai is the largest public port , while Mundra is the largest private sea port .
</item 6>

<item 7>
Geography of Nigeria
Plains rise to the north of the valleys . To the southwest of the Niger there is `` rugged '' highland , and to the southeast of the Benue hills and mountains
are found all the way to the border with Cameroon . Coastal plains are found in both the southwest and the southeast . Niger Delta ( edit ) This section needs
expansion . You can help by adding to it . ( January 2011 ) The Niger Delta is located in the southern part of Nigeria . It is one of the world 's largest
arcuate fan - shaped river deltas . The riverine area of the Niger Delta is a coastal belt of swamps bordering the Atlantic ocean . The swamps are vegetated
tidal flats formed by a reticulate pattern of interconnected meandering creeks and distributaries of the River Niger . Vegetation of the Niger Delta ( edit )
The vegetation of the Niger Delta consist mainly of forest swamps . The forest are of two types , nearest the sea is a belt of saline / brackish Mangrove swamp
separated from the sea by sand beach ridges within the mangrove swamp . Numerous sandy islands occur with fresh water vegetation .
</item 7>

<item 8>
Agriculture in India
For example , one study reports 12 sites in the southern Indian states of Andhra Pradesh and Karnataka providing clear evidence of agriculture of pulses ( Vigna
radiata and Macrotyloma uniflorum ) , millet - grasses ( Brachiaria ramosa and Setaria verticillata ) , wheats ( Triticum dicoccum , Triticum durum / aestivum )
, barley ( Hordeum vulgare ) , hyacinth bean ( Lablab purpureus ) , pearl millet ( Pennisetum glaucum ) , finger millet ( Eleusine coracana ) , cotton (
Gossypium sp . ) , linseed ( Linum sp . ) , as well as gathered fruits of Ziziphus and two Cucurbitaceae . Some claim Indian agriculture began by 9000 BC as a
result of early cultivation of plants , and domestication of crops and animals . Settled life soon followed with implements and techniques being developed for
agriculture . Double monsoons led to two harvests being reaped in one year . Indian products soon reached trading networks and foreign crops were introduced .
</item 8>

<item 9>
Ring of Fire
Plateau Coromandel Coast Konkan False Divi Point Hindi Belt Ladakh Aksai Chin Gilgit - Baltistan Baltistan Shigar Valley Karakoram Saltoro Mountains Siachen
Glacier Bay of Bengal Gulf of Khambhat Gulf of Kutch Gulf of Mannar Trans - Karakoram Tract Wakhan Corridor Wakhjir Pass Lakshadweep Andaman and Nicobar Islands
Andaman Islands Nicobar Islands Maldive Islands Alpide belt Southeast Mainland Indochina Malay Peninsula Maritime Peninsular Malaysia Sunda Islands Greater
Sunda Islands Lesser Sunda Islands Indonesian Archipelago Timor New Guinea Bonis Peninsula Papuan Peninsula Huon Peninsula Huon Gulf Bird 's Head Peninsula
Gazelle Peninsula Philippine Archipelago Luzon Visayas Mindanao Leyte Gulf Gulf of Thailand East Indies Nanyang Alpide belt Asia - Pacific Tropical Asia Ring of
Fire Regions of Europe North Nordic Northwestern Scandinavia Scandinavian Peninsula Fennoscandia Baltoscandia Sápmi West Nordic Baltic Baltic Sea Gulf of
Bothnia Gulf of Finland Iceland Faroe Islands East Danubian countries Prussia Galicia Volhynia Donbass Sloboda Ukraine Sambia Peninsula Amber Coast Curonian
Spit Izyum
</item 9>

<item 10>
Eastern coastal plains
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 10>

<item 11>
Dead Sea
Kur - Araz Lowland Lankaran Lowland Alborz Absheron Peninsula Anatolia Cilicia Cappadocia Alpide belt South Greater India Indian subcontinent Himalayas Hindu
Kush Western Ghats Eastern Ghats Ganges Basin Ganges Delta Pashtunistan Punjab Balochistan Kashmir Kashmir Valley Pir Panjal Range Thar Desert Indus Valley
Indus River Delta Indus Valley Desert Indo - Gangetic Plain Eastern coastal plains Western Coastal Plains Meghalaya subtropical forests MENASA Lower Gangetic
plains moist deciduous forests Northwestern Himalayan alpine shrub and meadows Doab Bagar tract Great Rann of Kutch Little Rann of Kutch Deccan Plateau
Coromandel Coast Konkan False Divi Point Hindi Belt Ladakh Aksai Chin Gilgit - Baltistan Baltistan Shigar Valley Karakoram Saltoro Mountains Siachen Glacier Bay
of Bengal Gulf of Khambhat Gulf of Kutch Gulf of Mannar Trans - Karakoram Tract Wakhan Corridor Wakhjir Pass Lakshadweep Andaman and Nicobar Islands Andaman
Islands Nicobar Islands Maldive Islands Alpide belt Southeast Mainland Indochina Malay Peninsula Maritime Peninsular Malaysia Sunda Islands Greater
</item 11>

<item 12>
Sub-Saharan Africa
Indo - Gangetic Plain Eastern coastal plains Western Coastal Plains Meghalaya subtropical forests MENASA Lower Gangetic plains moist deciduous forests
Northwestern Himalayan alpine shrub and meadows Doab Bagar tract Great Rann of Kutch Little Rann of Kutch Deccan Plateau Coromandel Coast Konkan False Divi
Point Hindi Belt Ladakh Aksai Chin Gilgit - Baltistan Baltistan Shigar Valley Karakoram Saltoro Mountains Siachen Glacier Bay of Bengal Gulf of Khambhat Gulf of
Kutch Gulf of Mannar Trans - Karakoram Tract Wakhan Corridor Wakhjir Pass Lakshadweep Andaman and Nicobar Islands Andaman Islands Nicobar Islands Maldive
Islands Alpide belt Southeast Mainland Indochina Malay Peninsula Maritime Peninsular Malaysia Sunda Islands Greater Sunda Islands Lesser Sunda Islands
Indonesian Archipelago Timor New Guinea Bonis Peninsula Papuan Peninsula Huon Peninsula Huon Gulf Bird 's Head Peninsula Gazelle Peninsula Philippine
Archipelago Luzon Visayas Mindanao Leyte Gulf Gulf of Thailand East Indies Nanyang Alpide belt Asia - Pacific Tropical Asia Ring of Fire Regions of Europe North
Nordic Northwestern Scandinavia Scandinavian Peninsula
</item 12>

<item 13>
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
</item 13>

<item 14>
Economy of India
India receives an average annual rainfall of 1,208 millimetres ( 47.6 in ) and a total annual precipitation of 4000 billion cubic metres , with the total
utilisable water resources , including surface and groundwater , amounting to 1123 billion cubic metres . 546,820 square kilometres ( 211,130 sq mi ) of the
land area , or about 39 % of the total cultivated area , is irrigated . India 's inland water resources and marine resources provide employment to nearly six
million people in the fisheries sector . In 2010 , India had the world 's sixth - largest fishing industry . Amul Dairy Plant at Anand was a highly successful
co-operative started during the green revolution in the 1960s India exports more than 100,000 tonnes of processed cashew kernels every year . There are more
than 600 cashew processing units in Kollam alone . India is the largest producer of milk , jute and pulses , and has the world 's second - largest cattle
population with 170 million animals in 2011 .
</item 14>

<item 15>
Graph query row:
plains: Eastern Coastal Plains
relationship: LOCATED_IN
related: West Bengal
kind: state
</item 15>

<item 16>
Sub-Saharan Africa
Arabian Peninsula Najd Hejaz Tihamah Eastern Arabia South Arabia Hadhramaut Arabian Peninsula coastal fog desert Tigris -- Euphrates Mesopotamia Upper
Mesopotamia Lower Mesopotamia Sawad Nineveh plains Akkad ( region ) Babylonia Canaan Aram Eber - Nari Suhum Eastern Mediterranean Mashriq Kurdistan Levant
Southern Levant Transjordan Jordan Rift Valley Israel Levantine Sea Golan Heights Hula Valley Galilee Gilead Judea Samaria Arabah Anti-Lebanon Mountains Sinai
Peninsula Arabian Desert Syrian Desert Fertile Crescent Azerbaijan Syria Palestine Iranian Plateau Armenian Highlands Caucasus Caucasus Mountains Greater
Caucasus Lesser Caucasus North Caucasus South Caucasus Kur - Araz Lowland Lankaran Lowland Alborz Absheron Peninsula Anatolia Cilicia Cappadocia Alpide belt
South Greater India Indian subcontinent Himalayas Hindu Kush Western Ghats Eastern Ghats Ganges Basin Ganges Delta Pashtunistan Punjab Balochistan Kashmir
Kashmir Valley Pir Panjal Range Thar Desert Indus Valley Indus River Delta Indus Valley Desert Indo - Gangetic Plain Eastern coastal plains Western Coastal
Plains Meghalaya subtropical forests MENASA Lower
</item 16>

<item 17>
Eastern coastal plains
Eastern coastal plains - Wikipedia Eastern coastal plains Jump to : navigation , search This article relies largely or entirely on a single source . Relevant
discussion may be found on the talk page . Please help improve this article by introducing citations to additional sources . ( May 2015 ) View of Fields at
Biccavolu , Eastern coastal plains , Andhra Pradesh The Eastern Coastal Plains refers to a wide stretch of landmass of India , lying between the Eastern Ghats
and the Bay of Bengal . It is wider and leveled than the western coastal plains and stretches from Tamil Nadu in the south to West Bengal in the north through
Andhra Pradesh and Odisha . Chilka Lake is a brackish water lake along the eastern coastal plain . It lies in the state of Odisha and stretches to the south of
the Mahanadi Delta . Deltas of many of India 's rivers form a major portion of these plains . The Mahanadi , Godavari , Kaveri and Krishna rivers drain these
plains . The region receives both the Northeast & Southwest monsoon rains with its annual rainfall averaging between 1,000 and 3,000 mm ( 39 and 118 in ) .
</item 17>

<item 18>
Agriculture in India
Bhumivargaha , an Indian Sanskrit text , suggested to be 2500 years old , classifies agricultural land into 12 categories : urvara ( fertile ) , ushara ( barren
) , maru ( desert ) , aprahata ( fallow ) , shadvala ( grassy ) , pankikala ( muddy ) , jalaprayah ( watery ) , kachchaha ( contiguous to water ) , sharkara (
full of pebbles and pieces of limestone ) , sharkaravati ( sandy ) , nadimatruka ( watered from a river ) , and devamatruka ( rainfed ) . Some archaeologists
believe that rice was a domesticated crop along the banks of the river Ganges in the sixth millennium BC . So were species of winter cereals ( barley , oats ,
and wheat ) and legumes ( lentil and chickpea ) grown in northwest India before the sixth millennium BC .
</item 18>

<item 19>
Eastern coastal plains
pp. 20 -- 21 . ISBN 8171725163 . Geography of India Climate Climate Climatic regions Geology Fossil Parks Geology of India Indian Plate Stones Landforms Beaches
Canals Desert Extreme points Glaciers Islands Lakes Mountains Rivers Valleys Volcanoes Waterfalls Plains Indo - Gangetic Eastern Coastal Western Coastal Regions
North India Northeast India East India South India West India Central India Subdivisions Autonomous administrative divisions States and territories Districts
Cities Towns Municipalities Environment Biogeographic classification Ecoregions Fauna Flora Forests Issues Protected Areas Wildlife This Indian location article
is a stub . You can help Wikipedia by expanding it . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Eastern_coastal_plains&oldid=812520937 ''
Categories : Plains of India Coasts of India India geography stubs Hidden categories : Articles needing additional references from May 2015 All articles needing
additional references India articles missing geocoordinate data All articles needing coordinates All stub articles Talk About Wikipedia हिन्दी Português தமிழ்
Edit links This page was last edited on 28 November 2017 , at 08 : 32 .
</item 19>

<item 20>
Agriculture in India
Crop yields vary significantly between Indian states . Some states produce two to three times more grain per acre than others . The table compares the statewide
average yields for a few major agricultural crops in India , for 2001 - 2002 . Crop Average farm yield in Bihar Average farm yield in Karnataka Average farm
yield in Punjab kilogram per hectare kilogram per hectare kilogram per hectare Wheat 2020 unknown 3880 Rice 1370 2380 3130 Pulses 610 470 820 Oil seeds 620 680
1200 Sugarcane 45510 79560 65300 Crop yields for some farms in India are within 90 % of the best achieved yields by farms in developed countries such as the
United States and in European Union . No single state of India is best in every crop . Tamil Nadu achieved highest yields in rice and sugarcane , Haryana in
wheat and coarse grains , Karnataka in cotton , Bihar in pulses , while other states do well in horticulture , aquaculture , flower and fruit plantations .
These differences in agricultural productivity are a function of local infrastructure , soil quality , micro-climates , local resources , farmer knowledge and
innovations .
</item 20>
=== END ITEM id=9583264712d6ed60 ===

=== ITEM id=2fb2fd824b19cacf ===
Gold sentences and facts:
Sentence 0: All I Want for Christmas Is You , a Night of Joy and Festivity is the first concert residency by American singer Mariah Carey . Performed annually at the Beacon Theatre in Manhattan , New York , the residency began on December 15 , 2014 , and will conclude on December 22 , 2017 , after completing six legs and thirty - four shows . Billboard revealed that the six dates had sold out with a total of 16,196 tickets while grossing $1.5 million during the first leg of the residency . The main set list for the show encompassed songs from Merry Christmas and Merry Christmas II You , with additional non-holiday tracks . The show also included `` a cast of forty , including a gospel choir , a clutch of carolers , several acrobats and a hyperactive round of kid singer / dancers . ''
  Fact 0.0: 'All I Want for Christmas Is You, a Night of Joy and Festivity' is the first concert residency by American singer Mariah Carey.
  Fact 0.1: The residency is performed annually at the Beacon Theatre in Manhattan, New York.
  Fact 0.2: The residency began on December 15, 2014.
  Fact 0.3: The residency will conclude on December 22, 2017.
  Fact 0.4: The residency completes six legs and thirty-four shows.
  Fact 0.5: Billboard revealed that the six dates had sold out with a total of 16,196 tickets.
  Fact 0.6: The six dates grossed $1.5 million during the first leg of the residency.
  Fact 0.7: The main set list for the show encompassed songs from Merry Christmas and Merry Christmas II You.
  Fact 0.8: The main set list for the show included additional non-holiday tracks.
  Fact 0.9: The show included a cast of forty.
  Fact 0.10: The show's cast included a gospel choir, a clutch of carolers, several acrobats, and a hyperactive round of kid singer/dancers.

Retrieved items:
<item 1>
All I Want for Christmas Is You, a Night of Joy and Festivity
Jump up ^ Gamboa , Glenn ( October 31 , 2014 ) . `` Mariah Carey sets holiday shows at Beacon Theatre '' . Newsday . Retrieved January 28 , 2015 . ^ Jump up to
: Farber , Jim ( December 15 , 2014 ) . `` Mariah Carey overdoes herself at wavering Beacon Theatre show : concert review '' . Daily News . New York . Retrieved
January 28 , 2015 . ^ Jump up to : Stern , Bradley ( August 18 , 2014 ) . `` Mariah Carey Announces ' The Elusive Chanteuse Show ' : See The First Tour Dates ''
. Idolator . Archived from the original on October 6 , 2017 . Retrieved October 6 , 2017 . ^ Jump up to : Brandle , Lars ( September 18 , 2014 ) . `` Mariah
Carey Announces ' Elusive Chanteuse ' Tour of Australia '' . Billboard . Archived from the original on October 6 , 2017 .
</item 1>

<item 2>
All I Want for Christmas Is You, a Night of Joy and Festivity
I Am Mariah . The Elusive Chanteuse Live albums MTV Unplugged Compilation albums # 1 's Greatest Hits The Remixes The Ballads The Essential Mariah Carey # 1 to
Infinity Soundtrack albums Glitter Video albums The First Vision MTV Unplugged + 3 Here Is Mariah Carey Fantasy : Mariah Carey at Madison Square Garden Around
the World # 1 's The Adventures of Mimi Television VH1 Divas American Idol A Christmas Melody Mariah 's World Concert tours Music Box Tour Daydream World Tour
Butterfly World Tour Rainbow World Tour Charmbracelet World Tour The Adventures of Mimi Angels Advocate Tour The Elusive Chanteuse Show The Sweet Sweet Fantasy
Tour All the Hits Tour The # 1 's Tour Concert residencies Live at the Pearl All I Want for Christmas Is You , a Night of Joy and Festivity # 1 to Infinity
Fragrances M by Mariah Carey Luscious Pink Forever Companies Monarc Entertainment Butterfly MC Records Related topics Tommy Mottola Nick Cannon Lionel Cole
James Packer VH1 Divas Book Portal Retrieved from `` https://en.wikipedia.org/w/index.
</item 2>

<item 3>
All I Want for Christmas Is You, a Night of Joy and Festivity
195 / 74,089 ( 93 % ) $7,335,589 Cancelled shows ( edit ) Date Venue City Country Reason 2017 November 17 , 2017 Caesars Windsor Windsor Canada `` Artist
illness '' ( Upper respiratory infection ) November 18 , 2017 Chicago Theatre Chicago United States November 20 , 2017 Sands Bethlehem Event Center Bethlehem
November 21 , 2017 Seneca Niagara Events Center Niagara Falls November 22 , 2017 Hard Rock Rocksino Northfield Park Cleveland November 24 , 2017 MGM National
Harbor Washington , D.C. November 25 , 2017 Borgata Hotel Casino & Spa Atlantic City November 28 , 2017 Beacon Theatre New York City December 1 , 2017
References ( edit ) Jump up ^ Lopez , Francisco ( October 31 , 2014 ) . `` Mariah Carey 's ' All I Want For Christmas Is You ' performance at the Beacon NYC ''
. AXS.com . Retrieved January 28 , 2015 . Jump up ^ Gamboa , Glenn ( October 31 , 2014 ) .
</item 3>

<item 4>
All I Want for Christmas Is You, a Night of Joy and Festivity
Jump up ^ Caramanica , Jon ( December 16 , 2014 ) . `` A Diva and a Holiday , Intertwined '' . The New York Times . Retrieved January 28 , 2015 . Jump up ^ ``
Mariah Carey kicks off Christmas extravaganza in NYC '' . Rap - Up . December 16 , 2014 . Archived from the original on October 6 , 2017 . Retrieved October 6 ,
2017 . ^ Jump up to : `` Billboard Boxscore : : Current Scores '' . Billboard . January 28 , 2015 . Archived from the original on January 28 , 2015 . ^ Jump up
to : Goodman , Jessica ( October 9 , 2015 ) . `` Mariah Carey announces second annual Christmas concert series '' . E ! News . Retrieved October 16 , 2015 .
Jump up ^ Lee , Ashley ( December 19 , 2014 ) .
</item 4>

<item 5>
All I Want for Christmas Is You, a Night of Joy and Festivity
wikipedia.org/w/index.php?title=All_I_Want_for_Christmas_Is_You,_a_Night_of_Joy_and_Festivity&oldid=819618785 '' Categories : 2014 concert residencies 2015
concert residencies 2016 concert residencies 2017 concert residencies Mariah Carey concert residencies Christmas music Hidden categories : Pages using div col
with deprecated parameters Talk Contents About Wikipedia Español Bahasa Indonesia Português Edit links This page was last edited on 10 January 2018 , at 10 : 27
. Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of
Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 5>

<item 6>
All I Want for Christmas Is You, a Night of Joy and Festivity
Jump up ^ Lee , Ashley ( December 19 , 2014 ) . `` Mariah Carey Basks in Christmas Chart Reign at NYC 's Beacon Theater : Concert Review '' . The Hollywood
Reporter . Retrieved January 28 , 2015 . Jump up ^
http://www.etonline.com/news/204548_john_legend_makes_a_surprise_appearance_at_mariah_carey_nyc_concert_watch/ Jump up ^
http://www.rap-up.com/2016/12/09/mariah-carey-r-kelly-perform-the-christmas-song/ Jump up ^ `` Current Boxscore '' . Archived from the original on January 17 ,
2017 . Jump up ^ `` Current Boxscore '' . Archived from the original on January 1 , 2018 . Jump up ^ `` Current Boxscore '' . Archived from the original on
January 10 , 2018 . Jump up ^ http://www.torontosun.
</item 6>

<item 7>
All I Want for Christmas Is You, a Night of Joy and Festivity
Billboard . Archived from the original on October 6 , 2017 . Retrieved October 6 , 2017 . ^ Jump up to : Gamboa , Glen ( October 31 , 2014 ) . `` Mariah Carey
sets holiday shows at Beacon Theatre '' . Newsday . Archived from the original on October 6 , 2017 . Retrieved October 6 , 2017 . Jump up ^ Smith , Courtney E.
( November 3 , 2014 ) . `` Mariah Carey Announces NYC Christmas Concerts '' . Radio.com . Archived from the original on October 6 , 2017 . Retrieved October 6 ,
2017 . Jump up ^ Horowitz , Steven J. ( December 16 , 2014 ) . `` Mariah Carey Brings Christmas Cheer to NYC 's Beacon Theater '' . Billboard . Retrieved
January 28 , 2015 . Jump up ^ Caramanica , Jon ( December 16 , 2014 ) .
</item 7>

<item 8>
All I Want for Christmas Is You, a Night of Joy and Festivity
eonline.com/news/896163/mariah-carey-further-postpones-christmas-tour-over-health-issues Book : Merry Christmas II You ( hide ) Mariah Carey Albums Songs Awards
and nominations Singles Videography Performances Studio albums Mariah Carey Emotions Music Box Merry Christmas Daydream Butterfly Rainbow Charmbracelet The
Emancipation of Mimi E = MC2 Memoirs of an Imperfect Angel Merry Christmas II You Me . I Am Mariah .
</item 8>

<item 9>
All I Want for Christmas Is You, a Night of Joy and Festivity
During the Australasian leg , Carey announced that she would take up residency at the Beacon Theatre in the New York City borough of Manhattan to be performed
annually in December , as a twentieth anniversary celebration of the release of her first Christmas album , Merry Christmas , in 1994 , as well as her second
Christmas album , Merry Christmas II You ( 2010 ) . Carey said in an announcement `` I ca n't imagine being anywhere more special than live on stage , in my
hometown , celebrating with my fans during the Christmas season , my most treasured time of the year , I ca n't wait ! '' Critical reception ( edit ) Jim Farber
of the New York Daily News stated that while Carey `` seemed nervous and out - of - breath , '' the show had `` a strange allure . '' Steven J. Horowitz from
Billboard praised the singer 's first performance at the venue , writing : `` Carey accomplished what she came to do : spread Christmas cheer . '' Jon
Caramanica from The New York Times who also reviewed the first show wrote the singer felt `` utterly at ease '' and commended her engagement with the audience .
</item 9>

<item 10>
All I Want for Christmas Is You, a Night of Joy and Festivity
of shows 6 in 2014 8 in 2015 9 in 2016 11 in 2017 34 in total Attendance 65,195 ( 93 % ) Box office $7,335,589 Mariah Carey concert chronology The Elusive
Chanteuse Show ( 2014 ) All I Want for Christmas Is You , a Night of Joy & Festivity ( 2014 - 17 ) Number 1 to Infinity ( 2015 -- 17 ) All I Want for Christmas
Is You , a Night of Joy and Festivity is the first concert residency by American singer Mariah Carey . Performed annually at the Beacon Theatre in Manhattan ,
New York , the residency began on December 15 , 2014 , and will conclude on December 22 , 2017 , after completing six legs and thirty - four shows . Billboard
revealed that the six dates had sold out with a total of 16,196 tickets while grossing $1.5 million during the first leg of the residency .
</item 10>

<item 11>
All I Want for Christmas Is You, a Night of Joy and Festivity
Commercial performance ( edit ) Following the announcement of the residency in October 2014 , tickets for shows on December 15 , 16 , 18 and 20 went on pre-sale
on November 3 for Citigroup cardholders , while general release followed a week later on November 10 . Additional dates for December 21 and 22 were later
released . Billboard later announced that the six dates generated a 100 % attendance , with Carey playing to a total of 16,196 people and the shows grossing
$1,563,173 in total . In October 2015 , a new string of dates were announced once again at the Beacon Theatre with tickets available on October 17 via
Ticketmaster . Set list ( edit ) This set list is representative of the performance on December 18 , 2014 . It is not necessarily representative of all concerts
for the duration of the shows . `` Hark ! The Herald Angels Sing '' / `` Gloria ( In Excelsis Dio ) '' `` Charlie Brown Christmas '' `` Oh Santa ! ''
</item 11>

<item 12>
All I Want for Christmas Is You, a Night of Joy and Festivity
`` Christmas ( Baby Please Come Home ) '' `` Silent Night '' `` Joy to the World '' `` When Christmas Comes '' `` Here Comes Santa Claus ( Right Down Santa
Claus Lane ) '' / `` Housetop Celebration '' `` Christmas Time Is in the Air Again '' `` O Holy Night '' `` Emotions '' `` We Belong Together '' `` Hero '' ``
All I Want for Christmas Is You '' Guest performers John Legend joined Carey to perform `` When Christmas Comes '' at the December 7 , 2016 , show . Legend is
featured on the single release studio version of the track . R Kelly joined Carey to perform a cover of Nat King Cole 's song `` The Christmas Song '' at the
December 8 , 2016 , show . Jussie Smollett joined Carey to perform `` Christmas Time Is in the Air Again '' on December 17 , 2016 . Residency dates ( edit )
Date Venue City Country Sellouts / Shows Attendance / Capacity Revenue Leg 1 -- North America December 15 , 2014 Beacon Theatre New York City United States 6 /
6 16,196 / 16,
</item 12>

<item 13>
Can't Get You Out of My Head
and White '' Kylie Christmas `` It 's the Most Wonderful Time of the Year '' `` Santa Claus Is Comin ' to Town '' `` Winter Wonderland '' `` Christmas Wrapping
'' `` Only You '' `` Every Day 's Like Christmas '' `` I 'm Gonna Be Warm This Winter '' `` 2000 Miles '' `` Have Yourself a Merry Little Christmas '' `` 100
Degrees '' Kylie Christmas : Snow Queen Edition `` Stay Another Day '' `` At Christmas '' `` Wonderful Christmastime '' `` I Wish It Could Be Christmas Everyday
'' `` Christmas Lights '' `` Everybody 's Free ( To Feel Good ) '' `` Night Fever '' Golden `` Dancing '' `` Stop Me from Falling '' `` Raining Glitter '' ARIA
Award for Single of the Year `` You 're the Voice '' by John Farnham ( 1987 ) `` Beds Are Burning '' by Midnight Oil ( 1988 ) `` Under the Milky Way '' by The
Church ( 1989 ) `` Crying in the Chapel '' by Peter Blakeley ( 1990 ) `` I Do n't Wanna Be with Nobody But You '' by Absent Friends ( 1991 ) `` Treaty ( Filthy
Lucre Remix ) '' by Yothu
</item 13>

<item 14>
All I Want for Christmas Is You, a Night of Joy and Festivity
2016 December 16 , 2016 December 17 , 2016 Leg 4 -- North America December 2 , 2017 Beacon Theatre New York City United States N / A N / A N / A December 4 ,
2017 December 5 , 2017 Leg 5 -- Europe December 9 , 2017 AccorHotels Arena Paris France N / A N / A N / A December 10 , 2017 Manchester Arena Manchester England
December 11 , 2017 The O2 Arena London 0 / 1 15,074 / 16,290 ( 92 % ) $1,525,000 Leg 6 -- North America December 14 , 2017 The Colosseum at Caesars Palace Las
Vegas United States 0 / 5 14,533 / 17,434 ( 83 % ) $1,897,495 December 16 , 2017 December 17 , 2017 December 20 , 2017 December 22 , 2017 Total 13 / 21 69,195 /
74,089 ( 93 % ) $7,
</item 14>

<item 15>
Can't Get You Out of My Head
Impossible Princess `` Too Far '' `` Cowboy Style '' `` Some Kind of Bliss '' `` Did It Again '' `` Breathe '' Light Years `` Spinning Around '' `` On a Night
Like This '' `` Your Disco Needs You '' `` Please Stay '' `` Butterfly '' `` Kids '' Fever `` Ca n't Get You Out of My Head '' `` In Your Eyes '' `` Love at
First Sight '' `` Come into My World '' Body Language `` Slow '' `` Red Blooded Woman '' `` Chocolate '' Ultimate Kylie `` I Believe in You '' `` Giving You Up
'' X `` 2 Hearts '' `` Wow '' `` In My Arms '' `` Speakerphone '' `` All I See '' `` The One '' Aphrodite `` All the Lovers '' `` Get Outta My Way '' `` Put
Your Hands Up ( If You Feel Love ) '' `` Aphrodite '' `` Better than Today '' A Kylie Christmas `` Let It Snow '' `` Santa Baby '' The Abbey Road Sessions ``
Flower '' Kiss Me Once `` Into the Blue '' `` I Was Gonna Cancel '' `` Sexercize '' `` Beautiful '' Kylie + Garibay `` Black and White '' Kylie Christmas `` It
's the Most Wonderful Time of the Year '' `` Santa Claus
</item 15>

<item 16>
All I Want for Christmas Is You, a Night of Joy and Festivity
196 / 16,196 ( 100 % ) $1,563,173 December 16 , 2014 December 18 , 2014 December 20 , 2014 December 21 , 2014 December 22 , 2014 Leg 2 -- North America December
8 , 2015 Beacon Theatre New York City United States N / A N / A N / A December 9 , 2015 December 11 , 2015 December 12 , 2015 December 14 , 2015 December 15 ,
2015 December 17 , 2015 December 18 , 2015 Leg 3 -- North America December 5 , 2016 Beacon Theatre New York City United States 7 / 9 23,392 / 24,169 ( 96 % )
$2,369,921 December 7 , 2016 December 8 , 2016 December 10 , 2016 December 11 , 2016 December 13 , 2016 December 14 , 2016 December 16 , 2016 December 17 ,
</item 16>

<item 17>
All I Want for Christmas Is You, a Night of Joy and Festivity
All I Want for Christmas is You , a Night of Joy and Festivity - wikipedia All I Want for Christmas is You , a Night of Joy and Festivity Jump to : navigation ,
search All I Want for Christmas Is You , a Night of Joy and Festivity Residency by Mariah Carey Location North America Europe Venue Various Associated albums
Merry Christmas & Merry Christmas II You Start date December 15 , 2014 ( 2014 - 12 - 15 ) End date December 22 , 2017 ( 2017 - 12 - 22 ) Legs 6 No.
</item 17>

<item 18>
All I Want for Christmas Is You, a Night of Joy and Festivity
The main set list for the show encompassed songs from Merry Christmas and Merry Christmas II You , with additional non-holiday tracks . The show also included
`` a cast of forty , including a gospel choir , a clutch of carolers , several acrobats and a hyperactive round of kid singer / dancers . '' Contents ( hide ) 1
Background and development 2 Critical reception 3 Commercial performance 4 Set list 5 Residency dates 5.1 Cancelled shows 6 References Background and
development ( edit ) Mariah Carey released her fourteenth studio album , titled Me . I Am Mariah ... The Elusive Chanteuse , on May 27 , 2014 . It debuted at
number three on the Billboard 200 album chart with opening week sales of 58,000 copies in the United States , and number one on the Top R&B / Hip - Hop Albums
chart . Carey embarked on her eighth concert tour called The Elusive Chanteuse Show in October and November later that year , whereby she performed concerts
throughout East Asia , South East Asia and Australasia .
</item 18>

<item 19>
All I Want for Christmas Is You, a Night of Joy and Festivity
Jump up ^ http://www.torontosun.com/2017/07/19/mariah-carey-brings-christmas-concert-series-to-las-vegas Jump up ^
http://windsorstar.com/news/local-news/mariah-carey-cancels-caesars-windsor-show Jump up ^
http://www.etonline.com/mariah-carey-cancels-first-shows-christmas-concert-due-respiratory-infection-91147 Jump up ^
http://www.billboard.com/articles/columns/pop/8038463/mariah-carey-cancels-shows-christmas-tour Jump up ^
http://metro.co.uk/2017/11/25/mariah-carey-cancels-more-christmas-tour-shows-for-a-few-extra-days-rest-7107422/ Jump up ^ http://www.eonline.
</item 19>

<item 20>
Go Tell It on the Mountain (song)
3 AM 1965 : Ray Conniff Singers on the album Here We Come A-Caroling 1971 : Bob Marley and the Wailers featuring Peter Tosh on the album The Best of The Wailers
1981 : Anne Murray on the album Christmas Wishes 1990 : Dolly Parton on the album Home for Christmas 1993 : Bruce Cockburn on the album Christmas 1996 : Vanessa
L. Williams on the album Star Bright 1998 : Cece Winans on the album His Gift 1999 : Garth Brooks on the album Garth Brooks and the Magic of Christmas 1999 :
Jewel on the album Joy : A Holiday Collection 2001 : Candi Staton on the album Christmas in My Heart 2001 : Fred Hammond on the album Christmas . Just Remember
2001 : Sara Evans on the album Country Christmas 2001 2002 : Jim Nabors on the album Jim Nabors Christmas 2003 : Oh Susanna on the album Maybe This Christmas
Too ?
</item 20>
=== END ITEM id=2fb2fd824b19cacf ===

=== ITEM id=b99616ec79f02f0b ===
Gold sentences and facts:
Sentence 0:  It is most known through the 1989 single by Kathy Mattea, released in conjunction with her album "Willow in the Wind", though the song was first recorded and released on the 1987 Don Williams album "Traces" and also released in 1988 by Clark's husband on his album "Old Friends".
  Fact 0.0: This song is most known through the 1989 single by Kathy Mattea.
  Fact 0.1: The 1989 single by Kathy Mattea was released in conjunction with her album Willow in the Wind.
  Fact 0.2: This song was first recorded and released on the 1987 Don Williams album Traces.
  Fact 0.3: This song was also released in 1988 by Clark's husband on his album Old Friends.
Sentence 1: This is a detailed discography for American country music artist Don Williams.
  Fact 1.0: The discography is detailed.
  Fact 1.1: The discography is for American country music artist Don Williams.

Retrieved items:
<item 1>
Cecil Gant
Cecil Gant (April 4, 1913 – February 4, 1951) was an American blues singer, songwriter and pianist, whose recordings of both ballads and "fiery piano rockers"
were successful in the mid- and late 1940s, and influenced the early development of rock and roll.

 His biggest hit was the 1944 ballad, "I Wonder".
</item 1>

<item 2>
Every Beat of My Heart (song)
"Every Beat of My Heart" is a rhythm and blues song by Johnny Otis.

 It was first recorded in 1954 by his group, The Royals (later to be known as The Midnighters).

 In 1961 Gladys Knight & the Pips recorded the song for their debut single on the Vee-Jay label.

 Credited to The Pips, it was the first of eleven releases by the group to make it to number one on the R&B/soul chart.

 It was also the group's first top ten on the "Billboard" Hot 100.

 "Every Beat of My Heart" was first recorded for the Huntom label, who later sold the master to Vee-Jay.

 At the time of the song's release, The Pips were on the Fury label where they re-recorded the song without piano.

 In an unusual occurrence, the Fury recording of the song also made the top twenty on the R&B Sides chart and also made the Hot 100.
</item 2>

<item 3>
Dean Martin Sings
Dean Martin Sings is the first studio album by Italian-American singer Dean Martin, released in 1953.

 It is the first long-play 10-inch album recorded by Martin for Capitol Records during two sessions recorded on the evening of November 20, 1952.

 The first session was recorded between 5 and 8 PM and it produced five songs featuring string arrangements.

 "There's My Lover" was recorded but not released.

 After a ninety-minute break, Martin was joined by a brass arrangement to record the remaining four songs.

 Seven of the eight songs on this album appeared in the Martin & Lewis film, "The Stooge".

 Two years later, the songs from this 10-inch album would be combined with four newly popular songs recorded between 1951 and 1953 to create a full-length
12-inch album.

 The 2005 Collectors' Choice reissue added four bonus songs recorded between 1949 and 1953 and was released with alternative cover artwork.
</item 3>

<item 4>
Leave Them Boys Alone
"Leave Them Boys Alone" is a song recorded by American country music artist Hank Williams Jr. with Waylon Jennings and Ernest Tubb.

 It was released in May 1983 as the second single from Williams' album "Strong Stuff".

 The song reached number 6 on the "Billboard" Hot Country Singles chart.

 It was written by Williams, Dean Dillon, Gary Stewart and Tanya Tucker.

 The song is notable for its combination of two singers associated with the outlaw movement with a country legend from the honky tonk days and golden age of the
Grand Ole Opry.

 Outlaw singers like Williams and Jennings saw themselves as taking country music back to its raw, honky tonk roots, and recording an up tempo song with Tubb
(who would never have received radio airplay in the late 1970s and early 80's) and reaching #6 was a slap in the face to the proponents of the country pop
sound.

 The lyrics of the song, much like Williams' "Family Tradition" echo the sentiment that the outlaw singers and their current escapades were predated by the hard
living honky tonkers of the 1950s such as Hank Williams, Sr.
</item 4>

<item 5>
Butterfly (Mariah Carey song)
"Butterfly" is a song by American singer and songwriter Mariah Carey from her sixth studio album of the same name.

 It was released as the second single from the album on December 1, 1997 by Columbia Records.

 The song was written, arranged and produced by Carey and Walter Afanasieff.

 "Butterfly" is a ballad combining elements of pop and gospel genres.

 Carey had originally conceived it as a house record with David Morales titled "Fly Away (Butterfly Reprise)".

 After realizing how personal the lyrics were and how they could be applied to "Butterfly", she wrote the album's title track with Afanasieff.

 On the song's lyrics, Carey sings to someone, telling them to spread their wings and release into the world on their own, like a butterfly.
</item 5>

<item 6>
Streets of Heaven (song)
"Streets of Heaven" is a song co-written and recorded by Australian country music artist Sherrié Austin.

 It was released in June 2003 as the first single and title track from her album "Streets of Heaven".

 Austin wrote the song with Paul Duncan and Al Kasha.
</item 6>

<item 7>
Progressive country
Progressive country is a subgenre of country music developed in the early 1970s.

 In the late 1960s and early 1970s, mainstream country music was dominated by the slick Nashville sound and the rock-influenced Bakersfield sound of artists
like Merle Haggard.

 A new generation of country artists emerged, influenced by contemporary rock music, singer-songwriters such as Bob Dylan, and the liberal politics of the 1960s
counterculture.
</item 7>

<item 8>
Don Williams discography
This is a detailed discography for American country music artist Don Williams.
</item 8>

<item 9>
Come On (Earl King song)
"Come On" (often called "Let the Good Times Roll") is a song written by New Orleans rhythm and blues artist Earl King.

 He first recorded the song as "Darling Honey Angel Child" in 1960 for the Ace Records subsidiary Rex.

 Later that year, he recorded it as a two-part song for Imperial Records using some new lyrics.

 Retitled "Come On", it was released in 1960 with "Come On - Part I” as the A-side backed with “Come On - Part II” (Imperial 5713).
</item 9>

<item 10>
Live Acoustic America
Live Acoustic America is an acoustic live recording of classic Howard Jones songs, released in 1996.

 It was recorded in Los Angeles to a sell out crowd and features Carol Steele on percussion.

 The acoustic tour travelled the world, with Jones playing venues in Europe, the USA and Jamaica.

 The tour accompanied the release of the piano-based album "In the Running" and featured pared-back versions of his hits, album tracks, and The Beatles cover
"Come Together".
</item 10>

<item 11>
Refugees of the Heart
Refugees of the Heart is the sixth solo studio album by Steve Winwood, released in 1990.

 The album contained the hit single, "One and Only Man", which topped the Mainstream Rock Tracks chart and saw the return of former Traffic bandmate Jim Capaldi
to Winwood's songwriting team.

 By coincidence, a Traffic reunion followed in 1994.

 Because of that collaboration, Winwood would not record another solo album until late 1997.

 Also "I Will Be Here" and "Another Deal Goes Down" were released as singles.

 Winwood stated about the closing track, “In The Light Of Day”: 'When Will and I wrote the song (.

.)

 it was our idea of what Nelson Mandela's dream was, while he was in prison.

 It was really just a fantasy of ours, but that’s what we based the song on.'
</item 11>

<item 12>
Can't Help Myself
"Can't Help Myself" is the first single released by the Australian synthpop/rock band Flowers, later known as Icehouse.

 It was released in May 1980 as a 7" vinyl single on independent label, Regular Records, five months ahead of debut album "Icehouse".

 A 10" vinyl single was released in July and had a cover depicting individual images of band members diagonally across the band's name and the single's title
(see infobox at right middle).

 It peaked at #10 on the Australian Singles Charts.
</item 12>

<item 13>
Night Is Fallin' in My Heart
"Night Is Fallin' in My Heart" is a song written by Dennis Linde.

 The song was first recorded by Country music artist J.P. Pennington for his 1991 album, "Whatever It Takes".

 It was later recorded and released as a single in October 1994 by American country music group Diamond Rio.

 It was the second single released from their third album, "Love a Little Stronger".

 It peaked at number 9 in the United States, and number 6 in Canada.
</item 13>

<item 14>
The Closer You Get...
The Closer You Get... is the seventh studio album by country music band Alabama, released in 1983.

 All three singles from this album — "The Closer You Get", "Lady Down on Love" and "Dixieland Delight" — reached Number One on the Hot Country Songs charts in
1983.

 "She Put the Sad in All His Songs" was also recorded by Ronnie Dunn (who formed the duo Brooks & Dunn with Kix Brooks in 1991) and was released by him as a
single in 1983.
</item 14>

<item 15>
Come from the Heart
"Come from the Heart" is a country music song written by Richard Leigh and Susanna Clark and published in 1987.

 It is most known through the 1989 single by Kathy Mattea, released in conjunction with her album "Willow in the Wind", though the song was first recorded and
released on the 1987 Don Williams album "Traces" and also released in 1988 by Clark's husband on his album "Old Friends".
</item 15>

<item 16>
Hjärtats trakt
Hjärtats trakt was released on 20 April 1993 and is a compilation album from Swedish pop artist Per Gessle.

 The album includes songs taken from Gessle's solo albums "Per Gessle" and "Scener".

 It was also released under license by the British record company Pickwick and it is the only Gessle album released by another label than EMI.

 In 1998 the album was re-released by the Dutch record company Disky Communications B.V. which is a subsidiary of EMI.
</item 16>

<item 17>
Soul to Preach To
"Soul to Preach To" is the first single released from Fuel's album "Puppet Strings".

 It is also the first single released featuring original lead singer Brett Scallions since Fuel's 2003 studio album "Natural Selection".
</item 17>

<item 18>
Hot Streets
Hot Streets is the tenth studio album (twelfth overall) by the American band Chicago, released in 1978.

 In many ways, "Hot Streets" marked the beginning of a new era for the band, turning to disco music, a move which would be derided in retrospect.

 It was also the band's first album with all-new material released since their second that didn't have a numbered title.

 It was also the first album not to feature original guitarist/vocalist Terry Kath, who died from an accidental self-inflicted gunshot wound in January 1978.

 He was replaced by Donnie Dacus on this album.
</item 18>

<item 19>
Hate to See Your Heart Break
"Hate to See Your Heart Break" is a song by American rock band Paramore, recorded for their 2013 self-titled fourth album "Paramore".

 It was re-recorded to feature vocals by Joy Williams (formerly of The Civil Wars) for the 2014 deluxe edition of the album, the first time Paramore has
collaborated with another artist or group on a studio recording.
</item 19>

<item 20>
Can We Talk
"Can We Talk" is a song recorded by American R&B singer Tevin Campbell and composed and produced by Babyface.

 It was the first single to be released from his double platinum second release "I'm Ready".

 The song hit top ten on the pop charts peaking at number nine on the "Billboard" Hot 100 and spent a total of three weeks at number one on the US R&B chart.

 It sold 500,000 copies and earned a gold certification from the Recording Industry Association of America.

 The song was also Nominated for a Grammy Award for Best Rhythm & Blues Vocal Performance - Male.

 It was also nominated and later won the Soul Train Music Award for Best R&B/Soul Single - Male ("Can We Talk").

 Cover versions of the hit song have been done by The Whispers, Sanchez, and Kirk Whalum (on his 2005 album "Kirk Whalum Performs the Babyface Songbook").

 The song was later covered by British boyband Code Red in 1996, for their debut album "Scarlet" and was released as the album's lead single becoming a modest
hit and reaching #1 in Asia.
</item 20>
=== END ITEM id=b99616ec79f02f0b ===

=== ITEM id=6e3f775912bb9c51 ===
Gold sentences and facts:
Sentence 0: The Apple Dumpling Gang is a 1975 American comedy-western film produced by Walt Disney Productions about a slick gambler named Russell Donovan (Bill Bixby) who is duped into taking care of a group of orphans who eventually strike gold during the California Gold Rush.
  Fact 0.0: The Apple Dumpling Gang is a 1975 American comedy-western film.
  Fact 0.1: The Apple Dumpling Gang was produced by Walt Disney Productions.
  Fact 0.2: The Apple Dumpling Gang is about a slick gambler named Russell Donovan.
  Fact 0.3: Russell Donovan is played by Bill Bixby.
  Fact 0.4: Russell Donovan is duped into taking care of a group of orphans.
  Fact 0.5: The group of orphans eventually strikes gold during the California Gold Rush.
Sentence 1: Heavyweights is a 1995 American comedy-drama film directed by Steven Brill and written by Brill with Judd Apatow.
  Fact 1.0: Heavyweights is a 1995 American comedy-drama film.
  Fact 1.1: Heavyweights was directed by Steven Brill.
  Fact 1.2: Heavyweights was written by Steven Brill with Judd Apatow.

Retrieved items:
<item 1>
All Ages: The Boston Hardcore Film
All Ages: The Boston Hardcore Film, a Gallery East Production in association with Stone Films/NYC, is a documentary directed by Drew Stone, which had its world
premier at the Independent Film Festival of Boston on April 27, 2012.

 The film features interviews, archival footage and the music of Boston’s early hardcore bands including Deep Wound, DYS, Gang Green, Impact Unit, Jerry's Kids,
Negative FX, SS Decontrol, The Freeze and The F.U.'s.

 Also featured in the film are interviews with renowned author Michael Patrick MacDonald ("Easter Rising", "All Souls"), Actress Christine Elise McCarthy,
Advertising Executive Jonathan Anastas, Thrasher Magazine Editor Jake Phelps, "American Hardcore" Director Paul Rachman, and Newbury Comics owner Michael
Dreese.

 "All Ages" has been released on DVD with numerous extras and director's commentary.
</item 1>

<item 2>
Three Ages
Three Ages is a 1923 black-and-white American feature-length silent comedy film starring comedian Buster Keaton and Wallace Beery.

 The first feature Keaton wrote, directed, produced, and starred in (unlike "The Saphead" (1920), in which he only acted), Keaton structured the film like three
inter-cut short films.

 The structure also worked as a satire of D. W. Griffith's 1916 film "Intolerance".

 The film was shot in this manner as a kind of insurance for the studio.

 While Keaton was a proven success in the short film medium, he had yet to prove himself as a feature-length star.

 Had the project flopped, the film would have been broken into three short films, each covering one of the 'Ages.'
</item 2>

<item 3>
Little Fauss and Big Halsy
Little Fauss and Big Halsy is a 1970 film directed by Sidney J. Furie, starring Robert Redford and Michael J. Pollard, also featuring Lauren Hutton, Noah Beery,
Jr. and Lucille Benson.
</item 3>

<item 4>
The Doom Generation
The Doom Generation is a 1995 American dark comedy film written and directed by Gregg Araki.

 It stars James Duval, Rose McGowan, and Johnathon Schaech.

 The film follows two troubled teenage lovers Amy Blue (McGowan) and Jordan White (Duval) who pick up a young handsome drifter named Xavier Red (Schaech).

 After he accidentally kills a store's clerk, the trio embarks on a journey full of sex, violence, and people from Amy's past.

 Billed as "A Heterosexual Movie by Gregg Araki", "The Doom Generation" is the second film in the director's trilogy known as the "Teenage Apocalypse Trilogy",
the first being "Totally Fucked Up" (1993) and the last one "Nowhere" (1997).

 The characters of Amy Blue and Jordan White are based on the Mark Beyer comic strip "Amy and Jordan".
</item 4>

<item 5>
Darby O'Gill and the Little People
Darby O'Gill and the Little People is a 1959 Walt Disney Productions feature film starring Albert Sharpe, Janet Munro, Sean Connery and Jimmy O'Dea, in a tale
about a wily Irishman and his battle of wits with leprechauns.

 The film was directed by Robert Stevenson and its screenplay written by Lawrence Edward Watkin after the books of Herminie Templeton Kavanagh.
</item 5>

<item 6>
Dunston Checks In
Dunston Checks In is a 1996 American family comedy film starring Eric Lloyd, Graham Sack, Jason Alexander, Faye Dunaway, Rupert Everett, Paul Reubens, Glenn
Shadix, and introducing Sam the Orangutan as Dunston.

 It was written by John Hopkins and Bruce Graham and directed by Ken Kwapis.
</item 6>

<item 7>
American Hardcore (film)
American Hardcore: The History of American Punk Rock 1980-1986 is a documentary directed by Paul Rachman and written by Steven Blush.

 It is based on the book "" also written by Blush.

 It was released on September 22, 2006 on a limited basis.

 The film features some early pioneers of the hardcore punk music scene including Bad Brains, Black Flag, D.O.A., Minor Threat, Minutemen, SSD, and others.

 It was released on DVD by Sony Pictures Home Entertainment on February 20, 2007.
</item 7>

<item 8>
Heavy Traffic
Heavy Traffic is a 1973 American adult animated comedy-drama film written and directed by Ralph Bakshi.

 The film, which begins, ends, and occasionally combines with live-action, explores the often surreal fantasies of a young New York cartoonist named Michael
Corleone, using pinball imagery as a metaphor for inner-city life.

 "Heavy Traffic" was Bakshi and producer Steve Krantz's follow-up to the film "Fritz the Cat".

 Though producer Krantz made varied attempts to produce an R-rated film, "Heavy Traffic" was given an X rating by the MPAA.

 The film received positive reviews and is widely considered to be Bakshi's biggest critical success.
</item 8>

<item 9>
The Apple Dumpling Gang (film)
The Apple Dumpling Gang is a 1975 American comedy-western film produced by Walt Disney Productions about a slick gambler named Russell Donovan (Bill Bixby) who
is duped into taking care of a group of orphans who eventually strike gold during the California Gold Rush.
</item 9>

<item 10>
Honey, I Blew Up the Kid
Honey, I Blew Up the Kid is a 1992 American comedy science fiction film and the sequel to the 1989 film "Honey, I Shrunk the Kids".

 Directed by Randal Kleiser and released by Walt Disney Pictures, the film stars Rick Moranis, Marcia Strassman, Robert Oliveri and Amy O'Neill, who reprise
their roles as Wayne, Diane, Nick, and Amy Szalinski respectively, as well as newcomer Keri Russell as Mandy Park, Nick's love interest and babysitter of Adam,
the Szalinskis' new two-year-old son, whose accidental exposure to Wayne's new industrial-sized growth machine causes him to gradually grow to enormous size.

 Made only three years after "Honey, I Shrunk the Kids", this film is set five years after the events depicted in the previous film.

 It was filmed in 1991.
</item 10>

<item 11>
The Apple Dumpling Gang Rides Again
The Apple Dumpling Gang Rides Again is a 1979 American comedy-western film produced by Walt Disney Productions and a sequel to "The Apple Dumpling Gang" (1975),
starring the comedy duo of Tim Conway and Don Knotts reprising their respective roles as Amos and Theodore.

 The film also stars Tim Matheson, Harry Morgan, and Kenneth Mars.

 Ruth Buzzi appears in a small cameo as a wild farsighted woman.

 Robert Totten, who directed installments of "Gunsmoke", also had a small part in the film.
</item 11>

<item 12>
The Sasquatch Gang
The Sasquatch Gang (also known as The Sasquatch Dumpling Gang) is a 2006 comedy film written and directed by Tim Skousen, the first assistant director on
"Napoleon Dynamite".
</item 12>

<item 13>
Winnie the Pooh (2011 film)
Winnie the Pooh is a 2011 American animated buddy musical comedy film produced by Walt Disney Animation Studios and released by Walt Disney Pictures.

 It is the 51st Disney animated feature film.

 Inspired by A. A. Milne's stories of the same name, the film is part of Disney's "Winnie the Pooh" franchise, the fifth theatrical "Winnie the Pooh" film
released, and Walt Disney Animation Studios' second adaptation of "Winnie-the-Pooh" stories.

 Jim Cummings reprises his vocal roles as Winnie the Pooh and Tigger, while series newcomers Travis Oates, Tom Kenny, Craig Ferguson, Bud Luckey, and Kristen
Anderson-Lopez provide the voices of Piglet, Rabbit, Owl, Eeyore, and Kanga, respectively.

 In the film, the aforementioned residents of the Hundred Acre Wood embark on a quest to save Christopher Robin from an imaginary culprit while Pooh deals with
a hunger for honey.
</item 13>

<item 14>
The Apple Dumpling Gang
The Apple Dumpling Gang is a 1971 novel by Jack Bickham, about a group of orphaned children during the California gold rush.

 They encounter a gambler who reluctantly helps them, as well as a pair of hapless robbers who are after the gold the children have found.
</item 14>

<item 15>
Heavyweights
Heavyweights is a 1995 American comedy-drama film directed by Steven Brill and written by Brill with Judd Apatow.

 The film centers around a fat camp for kids that is taken over by a fitness guru named Tony Perkis (Ben Stiller).
</item 15>

<item 16>
Hoodlum (film)
Hoodlum is a 1997 American crime drama film that gives a fictionalized account of the gang war between the Italian/Jewish mafia alliance and the Black gangsters
of Harlem that took place in the late 1920s and early 1930s.

 The film concentrated on Ellsworth "Bumpy" Johnson (Laurence Fishburne), Dutch Schultz (Tim Roth), and Lucky Luciano (Andy García).
</item 16>

<item 17>
Buddy Baker (composer)
Norman Dale "Buddy" Baker (January 4, 1918 – July 26, 2002) was an American composer who, together with Paul J. Smith, scored many Disney films, such as "The
Apple Dumpling Gang" in 1975, "The Apple Dumpling Gang Rides Again" in 1979, "The Shaggy D.A." in 1976, "The Many Adventures of Winnie the Pooh" in 1977, and
"The Fox and the Hound" in 1981.
</item 17>

<item 18>
Freebie and the Bean
Freebie and the Bean is a 1974 American action-comedy film about two off-beat police detectives who wreak havoc in San Francisco attempting to bring down a
local organized crime boss.

 The picture, a precursor to the buddy cop film genre popularized a decade later, stars James Caan, Alan Arkin, Loretta Swit and Valerie Harper.

 Harper was nominated for the Golden Globe for New Star of the Year for playing the Hispanic wife of Alan Arkin.

 The film was directed by Richard Rush.

 An article in Rolling Stone magazine alleged that Stanley Kubrick called "Freebie and the Bean" the best film of 1974.

 Arkin and Caan would not appear in another movie together until the 2008 film adaptation of "Get Smart".
</item 18>

<item 19>
Underdog (film)
Underdog is a 2007 American family superhero comedy film based on the 1960s cartoon series of the same name.

 Directed by Frederik Du Chau and written by Joe Piscatella, Adam Rifkin, and Craig A. Williams, the film stars Jim Belushi, Peter Dinklage, John Slattery, and
Patrick Warburton with the voice talents of Jason Lee, Amy Adams, and Brad Garrett.

 Unlike the TV series, the Underdog character is portrayed as a regular dog rather than an anthropomorphic one.

 Underdog, voiced by Jason Lee, was played by a lemon beagle named Leo sporting a red sweater and a blue cape.

 The film grossed $65.3 million worldwide.
</item 19>

<item 20>
Gun Shy (TV series)
Gun Shy is an American sitcom that was shown on CBS from March 15 to April 19, 1983.

 The series, produced by Walt Disney Productions, was based on its popular comedy-western films: "The Apple Dumpling Gang" and "The Apple Dumpling Gang Rides
Again".
</item 20>
=== END ITEM id=6e3f775912bb9c51 ===
