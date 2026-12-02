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

=== ITEM id=d9c54294aa4f9de1 ===
Gold sentences and facts:
Sentence 0: The New York – New Jersey Line War (also known as the N.J. Line War) refers to a series of skirmishes and raids that took place for over half a century between 1701 and 1765 at the disputed border between two American colonies, the Province of New York and the Province of New Jersey.
  Fact 0.0: The New York – New Jersey Line War is also known as the N.J. Line War.
  Fact 0.1: The New York – New Jersey Line War refers to a series of skirmishes and raids.
  Fact 0.2: The skirmishes and raids took place for over half a century.
  Fact 0.3: The skirmishes and raids took place between 1701 and 1765.
  Fact 0.4: The skirmishes and raids took place at the disputed border between two American colonies.
  Fact 0.5: The two American colonies were the Province of New York and the Province of New Jersey.
Sentence 1: The Province of New York (1664–1776) was a British proprietary colony and later royal colony on the northeast coast of North America.
  Fact 1.0: The Province of New York existed from 1664 to 1776.
  Fact 1.1: The Province of New York was a British proprietary colony.
  Fact 1.2: The Province of New York later became a royal colony.
  Fact 1.3: The Province of New York was on the northeast coast of North America.

Retrieved items:
<item 1>
New York – New Jersey Line War
The New York – New Jersey Line War (also known as the N.J. Line War) refers to a series of skirmishes and raids that took place for over half a century between
1701 and 1765 at the disputed border between two American colonies, the Province of New York and the Province of New Jersey.
</item 1>

<item 2>
Benedict Arnold
Benedict Arnold (January 14, 1741 [O.S. January 3, 1740] June 14, 1801) was a general during the American Revolutionary War, who fought for the American
Continental Army, and later defected to the British Army.

 While a general on the American side, he obtained command of the fortifications at West Point, New York (which after 1802 would become the site of the U.S.
Military Academy), overlooking the cliffs at the Hudson River (upriver from British-occupied New York City), and planned to surrender them to British forces.

 This plan was exposed in September 1780.

 He was commissioned into the British Army as a brigadier general.
</item 2>

<item 3>
Stamp Act 1765
The Stamp Act of 1765 (short title "Duties in American Colonies Act 1765"; 5 George III, c. 12) was an Act of the Parliament of Great Britain that imposed a
direct tax on the colonies of British America and required that many printed materials in the colonies be produced on stamped paper produced in London, carrying
an embossed revenue stamp.

 Printed materials included legal documents, magazines, playing cards, newspapers, and many other types of paper used throughout the colonies.

 Like previous taxes, the stamp tax had to be paid in valid British currency, not in colonial paper money.

 The purpose of the tax was to help pay for troops stationed in North America after the British victory in the Seven Years' War and its North American theater
of the French and Indian War.

 The Americans said that there was no military need for the soldiers because there were no foreign enemies on the continent, and the Americans had always
protected themselves against Indians.

 They suggested that it was actually a matter of British patronage to surplus British officers and career soldiers who should be paid by London.
</item 3>

<item 4>
British North America Acts
The British North America Acts 1867–1975 are the original names of a series of Acts at the core of the constitution of Canada.

 They were enacted by the Parliament of the United Kingdom and the Parliament of Canada.

 In Canada, some of the Acts were amended or repealed by the Constitution Act, 1982.

 The rest were renamed in Canada as the "Constitution Acts".

 In the United Kingdom, those Acts that were passed by the British Parliament remain under their original names.

 The term "British North America" (BNA) refers to the British colonies in North America.
</item 4>

<item 5>
Board of War
The Board of War, also known as the Board of War and Ordnance, was created by the Second Continental Congress as a special standing committee to oversee the
American Continental Army's administration and to make recommendations regarding the army to Congress.

 On January 24, 1776, Congressional delegate Edward Rutledge, echoing Gen. George Washington's own concerns, suggested that a war office similar to Britain's be
established.

 Pressure from Washington and the large volume of military business led Congress to establish the Board of War and Ordnance on June 12, 1776.

 Five delegates of Congress, initially John Adams, Roger Sherman, Benjamin Harrison, James Wilson, and Edward Rutledge, assisted by a permanent secretary,
Richard Peters, composed the Board of War.

 They assumed the prescribed responsibilities for compiling a master roster of all Continental Army officers; monitoring returns of all troops, arms, and
equipment; maintaining correspondence files; and securing prisoners of war.

 The Board of War began functioning on June 21, 1776.
</item 5>

<item 6>
Canada under British rule
Although confederation in 1867 led to an enlarged Dominion with increased autonomy over domestic affairs, Canada still remained a colony within the British
Empire and was thus subordinate to the British Parliament until the enactment of the Statute of Westminster in 1931.

 This statute recognized Canada as an independent peer coequal with the United Kingdom, and thus provided the Parliament of Canada with legislative sovereignty
over all federal matters except the power to change the constitutional laws of Canada which remained under the purview of the Parliament of the United Kingdom.

 Canada's final vestige of legal dependence on the United Kingdom was terminated in 1982 with the enactment of the Canada Act, subsequently providing Canada
with full legal sovereignty completely independent of the United Kingdom.
</item 6>

<item 7>
Province of New Jersey
The Province of New Jersey was one of the Middle Colonies of Colonial America and became the U.S. state of New Jersey in 1776.

 The province had originally been settled by Europeans as part of New Netherland, but came under English rule after the surrender of Fort Amsterdam in 1664,
becoming a proprietary colony.

 The English then renamed the province after the Isle of Jersey in the English Channel.

 The Dutch Republic reasserted control for a brief period in 1673–1674.

 After that it consisted of two political divisions, East Jersey and West Jersey, until they were united as a royal colony in 1702.

 The original boundaries of the province were slightly larger than the current state, extending into a part of the present state of New York, until the border
was finalized in 1773.
</item 7>

<item 8>
Charter colony
Charter colony is one of three classes of colonial government established in the 17th century English colonies in North America, the other classes being
proprietary colony and royal colony.

 The colonies of Rhode Island, Connecticut, and Massachusetts Bay were charter colonies.

 In a charter colony, Britain granted a charter to the colonial government establishing the rules under which the colony was to be governed.

 The charters of Rhode Island and Connecticut granted the colonists significantly more political liberty than other colonies.

 Rhode Island and Connecticut continued to use their colonial charters as their State constitutions after the American Revolution.
</item 8>

<item 9>
Biddle family
The American Biddle family of Philadelphia began when William Biddle (1630–1712) and Sarah Kempe (1634–1709), Quakers, emigrated from England to America in
1681, in part, to avoid religious persecution.

 Having acquired extensive rights to over 43000 acre of lands in Quaker West Jersey, they settled first at Burlington.

 Two third generation brothers, William Biddle, 3rd (1698–1756), and John Biddle (1707–1789), moved from Mount Hope (1684) near Bordentown to Philadelphia in
the 1720s and 1730s and constituted the first generation of the Philadelphia Biddle family.
</item 9>

<item 10>
Province of Pennsylvania
The Province of Pennsylvania, also known as the Pennsylvania Colony, was founded in English North America by William Penn on March 4, 1681 as dictated in a
royal charter granted by King Charles II.

 The name Pennsylvania, which translates roughly as "Penn's Woods", was created by combining the Penn surname (in honor of William's father, Admiral Sir William
Penn) with the Latin word "sylvania", meaning "forest land."

 The Province of Pennsylvania was one of the two major Restoration colonies, the other being the Province of Carolina.

 The proprietary colony's charter remained in the hands of the Penn family until the American Revolution, when the Commonwealth of Pennsylvania was created and
became one of the original thirteen states.
</item 10>

<item 11>
Province of New York
The Province of New York (1664–1776) was a British proprietary colony and later royal colony on the northeast coast of North America.

 As one of the Thirteen Colonies, New York achieved independence and worked with the others to found the United States.
</item 11>

<item 12>
Battle of Germantown
The Battle of Germantown was a major engagement in the Philadelphia campaign of the American Revolutionary War.

 It was fought on October 4, 1777, at Germantown, Pennsylvania, between the British Army led by Sir William Howe, and the American Continental Army, with the
2nd Canadian Regiment, under George Washington.
</item 12>

<item 13>
Canada under British rule
Canada first came under British rule with the Treaty of Paris (1763) which ceded New France, of which Canada was a part, to the British Empire.

 Gradually, other territories, colonies, and provinces that were part of British North America would be added to Canada.

 The Royal Proclamation of 1763 enlarged the colony of Canada under the name of the Province of Quebec, which with the Constitutional Act 1791 became known as
The Canadas.

 With the Act of Union 1840 Upper and Lower Canada were joined to become the United Province of Canada.

 Later, with Confederation in 1867, the British maritime colonies of New Brunswick and Nova Scotia were joined with the British colony of Canada to form the
Dominion of Canada, which was subsequently divided into four provinces, Ontario, Quebec, New Brunswick, and Nova Scotia.

 A number of other British colonies, such as Newfoundland and British Columbia, and large territories such as Rupert's Land initially remained outside of the
newly formed federation.

 Over time, the remaining colonies and territories within British North America came under the control of Canada until the current geographic extent of the
country was reached when Newfoundland and Labrador joined Canada in 1949.
</item 13>

<item 14>
1st Virginia State Regiment
The 1st Virginia State Regiment was a regiment of Virginia Militia that fought during the American Revolutionary War.

 The regiment was authorized by the General Assembly of the Commonwealth of Virginia in December 1776 as a force of regular troops for the Commonwealth's
defense.

 In 1777, Virginia had difficulty meeting its quota for the regular line of the Continental Army.

 As a result, in July 1777 under the command of Colonel George Gibson, the regiment began a march North to temporarily join the Continental Army in the
Philadelphia Campaign.

 In January 1778, the Virginia General Assembly passed an act directing that the 1st Virginia State Regiment "now in Continental service, be continued in said
service instead of the Ninth Virginia Regiment, made prisoners by the enemy in the Battle of Germantown."

 The regiment camped at Valley Forge in the winter of 1777-78 and at Middlebrook in the winter of 1778-79 and participated in the Battle of Monmouth.

 The regiment remained in the service of the Continental Army until late 1779 when redeployed Virginia.
</item 14>

<item 15>
Proprietary colony
A proprietary colony was a type of British colony mostly in North America and the Caribbean in the 17th century.

 In the British Empire, all land belonged to the ruler, and it was his prerogative to divide.

 Therefore, all colonial properties were partitioned by royal charter into one of four types: proprietary, royal, joint stock, or covenant.

 King Charles II used the proprietary solution to reward allies and focus his own attention on Britain itself.

 He offered his friends colonial charters which facilitated private investment and colonial self-government.

 The charters made the proprietor the effective ruler, albeit one ultimately responsible to English law and the king.

 Charles II gave New Netherland to his younger brother The Duke of York, who named it New York.

 He gave an area to William Penn who named it Pennsylvania.
</item 15>

<item 16>
Stamp Act Congress
The Stamp Act Congress or First Congress of the American Colonies was a meeting held between October 7 and 25, 1765 in New York City, consisting of
representatives from some of the British colonies in North America; it was the first gathering of elected representatives from several of the American colonies
to devise a unified protest against new British taxation.

 Parliament had passed the Stamp Act, which required the use of specially stamped paper for legal documents, playing cards, calendars, newspapers and dice for
virtually all business in the colonies, and was going into effect on November 1.
</item 16>

<item 17>
List of Continental Army units
The Continental Army was the national army of first the Thirteen Colonies, and then the independent United States, during the American Revolutionary War,
established by a resolution of the Congress on June 14, 1775, three days before the Battle of Bunker Hill, where it saw its first action under that title.

.

 The Continental Congress took a number of steps in the spring of 1775 to create the army in response to the Battles of Lexington and Concord in April and the
seizure of Fort Ticonderoga in May.

 The units composing the Continental Army changed frequently, especially in the first two years of the war.

 From 1777 to the close of the war, the organization of the Continental Army became progressively more systematic and sophisticated.

 The Continental Army that served at Yorktown in 1781 bore very little resemblance to the Continental Army that blockaded Boston in 1775.
</item 17>

<item 18>
Battle of Blue Licks
The Battle of Blue Licks, fought on August 19, 1782, was one of the last battles of the American Revolutionary War.

 The battle occurred ten months after Lord Cornwallis's famous surrender at Yorktown, which had effectively ended the war in the east.

 On a hill next to the Licking River in what is now Robertson County, Kentucky (but was then in Kentucky County, Virginia), a force of about 50 American and
Canadian Loyalists along with 300 American Indians ambushed and routed 182 Kentucky militiamen.

 It was the last victory for the Loyalists and Natives during the frontier war.
</item 18>

<item 19>
Siege of Yorktown
The Siege of Yorktown, also known as the Battle of Yorktown, the Surrender at Yorktown, German Battle or the Siege of Little York, ending on October 19, 1781,
at Yorktown, Virginia, was a decisive victory by a combined force of American Continental Army troops led by General George Washington and French Army troops
led by the Comte de Rochambeau over a British Army commanded by British peer and Lieutenant General Charles Cornwallis.

 The culmination of the Yorktown campaign, the siege proved to be the last major land battle of the American Revolutionary War in the North American theater, as
the surrender by Cornwallis, and the capture of both him and his army, prompted the British government to negotiate an end to the conflict.

 The battle boosted faltering American morale and revived French enthusiasm for the war, as well as undermining popular support for the conflict in Great
Britain.
</item 19>

<item 20>
History of the New Jersey State Constitution
Originally, the state of New Jersey was a single British colony, the Province of New Jersey.

 After the English Civil War, Charles II assigned New Jersey as a proprietary colony to be held jointly by Sir George Carteret and John Berkeley, 1st Baron
Berkeley of Stratton.

 Eventually, the collection of land fees, or quit-rents, from colonists proved inadequate for colonial profitability.

 Sir George Carteret sold his share of the colony to the Quakers in 1673.

 Following the sale, the land was divided into East and West Jersey.

 In 1681, West Jersey adopted a constitution.

 In 1683, East Jersey adopted one as well.

 In 1702, the colonies were united again under Anne, Queen of Great Britain, and adopted a constitution in 1776.
</item 20>
=== END ITEM id=d9c54294aa4f9de1 ===

=== ITEM id=017c8a1a8daee30d ===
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
Eastern coastal plains
Eastern coastal plains - Wikipedia Eastern coastal plains Jump to : navigation , search This article relies largely or entirely on a single source . Relevant
discussion may be found on the talk page . Please help improve this article by introducing citations to additional sources . ( May 2015 ) View of Fields at
Biccavolu , Eastern coastal plains , Andhra Pradesh The Eastern Coastal Plains refers to a wide stretch of landmass of India , lying between the Eastern Ghats
and the Bay of Bengal . It is wider and leveled than the western coastal plains and stretches from Tamil Nadu in the south to West Bengal in the north through
Andhra Pradesh and Odisha . Chilka Lake is a brackish water lake along the eastern coastal plain . It lies in the state of Odisha and stretches to the south of
the Mahanadi Delta . Deltas of many of India 's rivers form a major portion of these plains . The Mahanadi , Godavari , Kaveri and Krishna rivers drain these
plains . The region receives both the Northeast & Southwest monsoon rains with its annual rainfall averaging between 1,000 and 3,000 mm ( 39 and 118 in ) .
</item 1>

<item 2>
Dead Sea
Kur - Araz Lowland Lankaran Lowland Alborz Absheron Peninsula Anatolia Cilicia Cappadocia Alpide belt South Greater India Indian subcontinent Himalayas Hindu
Kush Western Ghats Eastern Ghats Ganges Basin Ganges Delta Pashtunistan Punjab Balochistan Kashmir Kashmir Valley Pir Panjal Range Thar Desert Indus Valley
Indus River Delta Indus Valley Desert Indo - Gangetic Plain Eastern coastal plains Western Coastal Plains Meghalaya subtropical forests MENASA Lower Gangetic
plains moist deciduous forests Northwestern Himalayan alpine shrub and meadows Doab Bagar tract Great Rann of Kutch Little Rann of Kutch Deccan Plateau
Coromandel Coast Konkan False Divi Point Hindi Belt Ladakh Aksai Chin Gilgit - Baltistan Baltistan Shigar Valley Karakoram Saltoro Mountains Siachen Glacier Bay
of Bengal Gulf of Khambhat Gulf of Kutch Gulf of Mannar Trans - Karakoram Tract Wakhan Corridor Wakhjir Pass Lakshadweep Andaman and Nicobar Islands Andaman
Islands Nicobar Islands Maldive Islands Alpide belt Southeast Mainland Indochina Malay Peninsula Maritime Peninsular Malaysia Sunda Islands Greater
</item 2>

<item 3>
Sub-Saharan Africa
Indo - Gangetic Plain Eastern coastal plains Western Coastal Plains Meghalaya subtropical forests MENASA Lower Gangetic plains moist deciduous forests
Northwestern Himalayan alpine shrub and meadows Doab Bagar tract Great Rann of Kutch Little Rann of Kutch Deccan Plateau Coromandel Coast Konkan False Divi
Point Hindi Belt Ladakh Aksai Chin Gilgit - Baltistan Baltistan Shigar Valley Karakoram Saltoro Mountains Siachen Glacier Bay of Bengal Gulf of Khambhat Gulf of
Kutch Gulf of Mannar Trans - Karakoram Tract Wakhan Corridor Wakhjir Pass Lakshadweep Andaman and Nicobar Islands Andaman Islands Nicobar Islands Maldive
Islands Alpide belt Southeast Mainland Indochina Malay Peninsula Maritime Peninsular Malaysia Sunda Islands Greater Sunda Islands Lesser Sunda Islands
Indonesian Archipelago Timor New Guinea Bonis Peninsula Papuan Peninsula Huon Peninsula Huon Gulf Bird 's Head Peninsula Gazelle Peninsula Philippine
Archipelago Luzon Visayas Mindanao Leyte Gulf Gulf of Thailand East Indies Nanyang Alpide belt Asia - Pacific Tropical Asia Ring of Fire Regions of Europe North
Nordic Northwestern Scandinavia Scandinavian Peninsula
</item 3>

<item 4>
Eastern coastal plains
The width of the plains varies between 100 and 130 km ( 62 to 80 miles ) . It is locally known as Utkal Plains in the Northern part between Cossye and
Rushikulya Rivers , Northern Circars in the Central part between Rushikulya and Krishna Rivers and , as Coromandel Coast in the Southern part from the south of
river Krishna till the Southern tip of Mainland India at Cape Comorin where it merges with the Western Coastal Plains . See also ( edit ) Western Coastal Plains
References ( edit ) Jump up ^ Sr. Bimcy ; Sr. Sisily ; Charlotte . Bibliographic information . Scholar Publishing House . pp. 20 -- 21 . ISBN 8171725163 .
</item 4>

<item 5>
Eastern coastal plains
pp. 20 -- 21 . ISBN 8171725163 . Geography of India Climate Climate Climatic regions Geology Fossil Parks Geology of India Indian Plate Stones Landforms Beaches
Canals Desert Extreme points Glaciers Islands Lakes Mountains Rivers Valleys Volcanoes Waterfalls Plains Indo - Gangetic Eastern Coastal Western Coastal Regions
North India Northeast India East India South India West India Central India Subdivisions Autonomous administrative divisions States and territories Districts
Cities Towns Municipalities Environment Biogeographic classification Ecoregions Fauna Flora Forests Issues Protected Areas Wildlife This Indian location article
is a stub . You can help Wikipedia by expanding it . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Eastern_coastal_plains&oldid=812520937 ''
Categories : Plains of India Coasts of India India geography stubs Hidden categories : Articles needing additional references from May 2015 All articles needing
additional references India articles missing geocoordinate data All articles needing coordinates All stub articles Talk About Wikipedia हिन्दी Português தமிழ்
Edit links This page was last edited on 28 November 2017 , at 08 : 32 .
</item 5>

<item 6>
Sub-Saharan Africa
Arabian Peninsula Najd Hejaz Tihamah Eastern Arabia South Arabia Hadhramaut Arabian Peninsula coastal fog desert Tigris -- Euphrates Mesopotamia Upper
Mesopotamia Lower Mesopotamia Sawad Nineveh plains Akkad ( region ) Babylonia Canaan Aram Eber - Nari Suhum Eastern Mediterranean Mashriq Kurdistan Levant
Southern Levant Transjordan Jordan Rift Valley Israel Levantine Sea Golan Heights Hula Valley Galilee Gilead Judea Samaria Arabah Anti-Lebanon Mountains Sinai
Peninsula Arabian Desert Syrian Desert Fertile Crescent Azerbaijan Syria Palestine Iranian Plateau Armenian Highlands Caucasus Caucasus Mountains Greater
Caucasus Lesser Caucasus North Caucasus South Caucasus Kur - Araz Lowland Lankaran Lowland Alborz Absheron Peninsula Anatolia Cilicia Cappadocia Alpide belt
South Greater India Indian subcontinent Himalayas Hindu Kush Western Ghats Eastern Ghats Ganges Basin Ganges Delta Pashtunistan Punjab Balochistan Kashmir
Kashmir Valley Pir Panjal Range Thar Desert Indus Valley Indus River Delta Indus Valley Desert Indo - Gangetic Plain Eastern coastal plains Western Coastal
Plains Meghalaya subtropical forests MENASA Lower
</item 6>

<item 7>
Eastern coastal plains
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 7>

<item 8>
Geography of Nigeria
Plains rise to the north of the valleys . To the southwest of the Niger there is `` rugged '' highland , and to the southeast of the Benue hills and mountains
are found all the way to the border with Cameroon . Coastal plains are found in both the southwest and the southeast . Niger Delta ( edit ) This section needs
expansion . You can help by adding to it . ( January 2011 ) The Niger Delta is located in the southern part of Nigeria . It is one of the world 's largest
arcuate fan - shaped river deltas . The riverine area of the Niger Delta is a coastal belt of swamps bordering the Atlantic ocean . The swamps are vegetated
tidal flats formed by a reticulate pattern of interconnected meandering creeks and distributaries of the River Niger . Vegetation of the Niger Delta ( edit )
The vegetation of the Niger Delta consist mainly of forest swamps . The forest are of two types , nearest the sea is a belt of saline / brackish Mangrove swamp
separated from the sea by sand beach ridges within the mangrove swamp . Numerous sandy islands occur with fresh water vegetation .
</item 8>

<item 9>
Ring of Fire
Aram Eber - Nari Suhum Eastern Mediterranean Mashriq Kurdistan Levant Southern Levant Transjordan Jordan Rift Valley Levantine Sea Golan Heights Hula Valley
Gaza Strip West Bank Galilee Gilead Judea Samaria Arabah Anti-Lebanon Mountains Sinai Peninsula Arabian Desert Syrian Desert Fertile Crescent Azerbaijan Syria
Palestine Iranian Plateau Armenian Highlands Caucasus Caucasus Mountains Greater Caucasus Lesser Caucasus North Caucasus South Caucasus Kur - Araz Lowland
Lankaran Lowland Alborz Absheron Peninsula Anatolia Cilicia Cappadocia Alpide belt South Greater India Indian subcontinent Himalayas Hindu Kush Western Ghats
Eastern Ghats Ganges Basin Ganges Delta Pashtunistan Punjab Balochistan Kashmir Kashmir Valley Pir Panjal Range Thar Desert Indus Valley Indus River Delta Indus
Valley Desert Indo - Gangetic Plain Eastern coastal plains Western Coastal Plains Meghalaya subtropical forests MENASA Lower Gangetic plains moist deciduous
forests Northwestern Himalayan alpine shrub and meadows Doab Bagar tract Great Rann of Kutch Little Rann of Kutch Deccan Plateau Coromandel Coast Konkan False
Divi Point Hindi Belt Ladakh Aksai Chin
</item 9>

<item 10>
Economy of India
India receives an average annual rainfall of 1,208 millimetres ( 47.6 in ) and a total annual precipitation of 4000 billion cubic metres , with the total
utilisable water resources , including surface and groundwater , amounting to 1123 billion cubic metres . 546,820 square kilometres ( 211,130 sq mi ) of the
land area , or about 39 % of the total cultivated area , is irrigated . India 's inland water resources and marine resources provide employment to nearly six
million people in the fisheries sector . In 2010 , India had the world 's sixth - largest fishing industry . Amul Dairy Plant at Anand was a highly successful
co-operative started during the green revolution in the 1960s India exports more than 100,000 tonnes of processed cashew kernels every year . There are more
than 600 cashew processing units in Kollam alone . India is the largest producer of milk , jute and pulses , and has the world 's second - largest cattle
population with 170 million animals in 2011 .
</item 10>
=== END ITEM id=017c8a1a8daee30d ===

=== ITEM id=96ccab5205566765 ===
Gold sentences and facts:
Sentence 0: The Day the Music Died The memorial marking the crash site , 2003 Accident summary Date February 3 , 1959 ( 1959 - 02 - 03 ) Summary Spatial disorientation , loss of control in near - IMC conditions Site Near Clear Lake , Iowa , United States 43 ° 13 ′ 13.3 '' N 93 ° 22 ′ 53.1 '' W ﻿ / ﻿ 43.220361 ° N 93.381417 ° W ﻿ / 43.220361 ; - 93.381417 Coordinates : 43 ° 13 ′ 13.3 '' N 93 ° 22 ′ 53.1 '' W ﻿ / ﻿ 43.220361 ° N 93.381417 ° W ﻿ / 43.220361 ; - 93.381417 Passengers Crew Fatalities 4 ( all ) Survivors 0 Aircraft type Beechcraft Bonanza Operator Dwyer Flying Service , Mason City , Iowa Registration N3794N Flight origin Mason City Municipal Airport , Iowa Destination Hector Airport , North Dakota
  Fact 0.0: The Day the Music Died has a memorial marking the crash site, photographed in 2003.
  Fact 0.1: The accident date was February 3, 1959 (1959-02-03).
  Fact 0.2: The accident summary is spatial disorientation and loss of control in near-IMC conditions.
  Fact 0.3: The accident site is near Clear Lake, Iowa, United States.
  Fact 0.4: The accident site coordinates are 43°13′13.3″N 93°22′53.1″W.
  Fact 0.5: The accident site coordinates are 43.220361°N 93.381417°W.
  Fact 0.6: The accident had 4 fatalities, all of the people involved.
  Fact 0.7: The accident had 0 survivors.
  Fact 0.8: The aircraft type was a Beechcraft Bonanza.
  Fact 0.9: The operator was Dwyer Flying Service, of Mason City, Iowa.
  Fact 0.10: The aircraft registration was N3794N.
  Fact 0.11: The flight origin was Mason City Municipal Airport, Iowa.
  Fact 0.12: The flight destination was Hector Airport, North Dakota.
Sentence 1: At the time , Holly and his band , consisting of Waylon Jennings , Tommy Allsup , and Carl Bunch , were playing on the `` Winter Dance Party '' tour across the United States Midwest . Rising artists Valens and Richardson had joined the tour , as well . The long journeys between venues on board the cold , uncomfortable tour buses adversely affected the performers , with cases of flu and even frostbite . After stopping at Clear Lake to perform , and frustrated by such conditions , Holly chose to charter a plane to reach their next venue in Moorhead , Minnesota . Richardson , who had the flu , swapped places with Jennings , taking his seat on the plane , while Allsup lost his seat to Valens on a coin toss . Soon after takeoff , late at night and in poor , wintry weather conditions , the pilot lost control of the light aircraft , a Beechcraft Bonanza , which subsequently crashed into a cornfield . Everyone on board was killed . The event has since been mentioned in various songs and films . A number of monuments have been erected at the crash site and in Clear Lake , where an annual memorial concert is also held at the Surf Ballroom , the venue that hosted the artists ' last performance .
  Fact 1.0: At the time, Holly and his band were playing on the 'Winter Dance Party' tour across the United States Midwest.
  Fact 1.1: Holly's band consisted of Waylon Jennings, Tommy Allsup, and Carl Bunch.
  Fact 1.2: Rising artists Valens and Richardson had joined the tour.
  Fact 1.3: The long journeys between venues on board the cold, uncomfortable tour buses adversely affected the performers.
  Fact 1.4: The performers had cases of flu.
  Fact 1.5: The performers had cases of frostbite.
  Fact 1.6: After stopping at Clear Lake to perform, and frustrated by such conditions, Holly chose to charter a plane.
  Fact 1.7: Holly chartered the plane to reach the next venue in Moorhead, Minnesota.
  Fact 1.8: Richardson, who had the flu, swapped places with Jennings, taking Jennings's seat on the plane.
  Fact 1.9: Allsup lost his seat to Valens on a coin toss.
  Fact 1.10: Soon after takeoff, late at night and in poor, wintry weather conditions, the pilot lost control of the light aircraft.
  Fact 1.11: The light aircraft was a Beechcraft Bonanza.
  Fact 1.12: The aircraft subsequently crashed into a cornfield.
  Fact 1.13: Everyone on board was killed.
  Fact 1.14: The event has since been mentioned in various songs and films.
  Fact 1.15: A number of monuments have been erected at the crash site.
  Fact 1.16: A number of monuments have been erected in Clear Lake.
  Fact 1.17: An annual memorial concert is also held at the Surf Ballroom.
  Fact 1.18: The Surf Ballroom was the venue that hosted the artists' last performance.

Retrieved items:
<item 1>
The Day the Music Died
The right wing tip had struck the ground first , sending the aircraft cartwheeling across the frozen field for 540 feet ( 160 m ) , before coming to rest
against a wire fence at the edge of Juhl 's property . The bodies of Holly and Valens had been ejected from the torn fuselage and lay near the wreckage .
Richardson 's body had been thrown over the fence and into the cornfield of Juhl 's neighbor Oscar Moffett , while pilot Peterson 's body was entangled in the
plane 's wreckage . With the rest of the entourage en route to Minnesota , ballroom manager Carroll Anderson , who had driven the party to the airport and
witnessed the plane 's takeoff , had to identify the bodies of the musicians . County coroner Ralph Smiley certified that all four victims died instantly ,
citing the cause of death as `` gross trauma to brain '' for the three artists and `` brain damage '' for the pilot . Aftermath ( edit ) Holly 's pregnant wife
, María Elena , learned of his death from the reports on television .
</item 1>

<item 2>
The Day the Music Died
The tail light was then observed gradually descending until it disappeared out of view . Around 1 : 00 am , when Peterson failed to make the expected radio
contact , repeated attempts to establish communication were made , at Dwyer 's request , by the radio operator , but they were all unsuccessful . Later that
morning , Dwyer , having heard no word from Peterson since his departure , took off in another airplane to retrace his planned route . Within minutes , at
around 9 : 35 am , he spotted the wreckage less than 6 mi ( 9.7 km ) northwest of the airport . The sheriff 's office , alerted by Dwyer , dispatched Deputy
Bill McGill , who drove to the crash site , a cornfield belonging to Albert Juhl . The Bonanza had impacted terrain at high speed , estimated to have been
around 170 mph ( 270 km / h ) , banked steeply to the right and in a nose - down attitude .
</item 2>

<item 3>
The Day the Music Died
Richardson , who had the flu , swapped places with Jennings , taking his seat on the plane , while Allsup lost his seat to Valens on a coin toss . Soon after
takeoff , late at night and in poor , wintry weather conditions , the pilot lost control of the light aircraft , a Beechcraft Bonanza , which subsequently
crashed into a cornfield . Everyone on board was killed . The event has since been mentioned in various songs and films . A number of monuments have been
erected at the crash site and in Clear Lake , where an annual memorial concert is also held at the Surf Ballroom , the venue that hosted the artists ' last
performance . Contents ( hide ) 1 Background 2 Flight arrangements 3 Take - off and crash 4 Aftermath 5 Official investigation 6 Subsequent investigations 7
Legacy 7.1 Notification of victims ' families 7.2 Memorials 7.2. 1 Films 7.2. 2 Memorial concerts 7.2. 3 Monuments 7.2. 4 Roads 7.2.
</item 3>

<item 4>
The Day the Music Died
The musician 's son , Jay Perry , took the opportunity to have his father 's body re-examined to verify the original findings , and asked forensic
anthropologist William Bass to carry out the procedure . Among the rumors surrounding the accident that this second examination sought to verify was that an
accidental firearm discharge took place on board the aircraft and caused the crash , since two months after the event , a farmer had found at the crash site a .
22 ( 5.6 mm ) pistol known to have belonged to Buddy Holly . Another rumor had Richardson surviving the initial impact and crawling out of the aircraft in
search for help , prompted by the fact that his body was found farther from the wreckage than the other three . Bass and his team took several X-rays of
Richardson 's body and eventually concluded that the musician had indeed died instantly from extensive , nonsurvivable fractures to almost all of his bones ; no
traces of lead were found from any bullet . Coroner Smiley 's original report was , therefore , confirmed . In March 2015 , the National Transportation Safety
Board ( NTSB ) received a request to reopen the investigation into the accident . The request was made by L.J.
</item 4>

<item 5>
The Day the Music Died
2 Reminiscing Showcase Holly in the Hills Giant 20 Golden Greats For the First Time Anywhere Words of Love Greatest Hits Down the Line : Rarities Memorial
Collection Tribute albums Not Fade Away ( Remembering Buddy Holly ) Rave On Buddy Holly Listen to Me : Buddy Holly Related Buddy Holly discography List of songs
Bob `` Bobby '' Montgomery María Elena Holly ( wife ) Norman Petty The Day The Music Died ( 1959 plane crash ) The Buddy Holly Story Buddy -- The Buddy Holly
Story `` Buddy Holly '' ( song ) Buddy Holly Center Book Ritchie Valens Studio albums Ritchie Valens Ritchie Live albums In Concert at Pacoima Jr . High
Compilation albums Ritchie Valens Memorial Album Ritchie Valens .
</item 5>

<item 6>
The Day the Music Died
In fact , no record exists of any name ever having been given to N3794N . The most widely accepted version of events was that Richardson had contracted flu
during the tour and asked Waylon Jennings for his seat on the plane . When Holly learned that Jennings was not going to fly , he said in jest : `` Well , I hope
your ol ' bus freezes up . '' Jennings responded : `` Well , I hope your ol ' plane crashes '' , a humorous but ill - fated response that haunted him for the
rest of his life . Ritchie Valens , who once had a fear of flying , asked Tommy Allsup for his seat on the plane . The two agreed to toss a coin to decide . Bob
Hale , a DJ with KRIB - AM , was working the concert that night and flipped the coin in the ballroom 's side - stage room shortly before the musicians departed
for the airport . Valens won the coin toss for the seat on the flight . In contradiction to the testimony of Allsup and Jennings , Dion has since said that
Holly approached him along with Valens and The Bopper to join the flight , not Holly 's bandmates .
</item 6>

<item 7>
The Day the Music Died
The Day the Music Died - wikipedia The Day the Music Died Jump to : navigation , search This article is about the plane crash . For other uses , see The Day the
Music Died ( disambiguation ) . The Day the Music Died The memorial marking the crash site , 2003 Accident summary Date February 3 , 1959 ( 1959 - 02 - 03 )
Summary Spatial disorientation , loss of control in near - IMC conditions Site Near Clear Lake , Iowa , United States 43 ° 13 ′ 13.3 '' N 93 ° 22 ′ 53.1 '' W ﻿
/ ﻿ 43.220361 ° N 93.381417 ° W ﻿ / 43.220361 ; - 93.381417 Coordinates : 43 ° 13 ′ 13.3 '' N 93 ° 22 ′ 53.1 '' W ﻿ / ﻿ 43.220361 ° N 93.381417 ° W ﻿ /
43.220361 ; - 93.381417 Passengers Crew Fatalities 4 ( all ) Survivors 0 Aircraft type Beechcraft Bonanza Operator Dwyer Flying Service ,
</item 7>

<item 8>
The Day the Music Died
Paquette also created a similar stainless - steel monument to the three musicians located outside the Riverside Ballroom in Green Bay , Wisconsin , where Holly
, the Big Bopper , and Valens played their second - to - last show on the night of February 1 , 1959 . This second memorial was unveiled on July 17 , 2003 . In
February 2009 , a further memorial made by Paquette for pilot Roger Peterson was unveiled at the crash site . A large plasma - cut steel set of Wayfarer - style
glasses , constructed by Michael Connor of Clear Lake , similar to those Holly wore , sits at the access point to the crash site . Roads ( edit ) A road
originating near the Surf Ballroom , extending north and passing to the west of the crash site , is now known as Buddy Holly Place . Songs ( edit ) `` American
Pie '' The song `` American Pie '' dubbed the accident `` The Day The Music Died '' Problems playing this file ? See media help . Eddie Cochran 's `` Three
Stars '' ( 1959 ) is the first song to commemorate the musicians .
</item 8>

<item 9>
The Day the Music Died
Jay P. Richardson , the son of the Big Bopper , was among the participating artists , and Bob Hale was the master of ceremonies , as he was at the 1959 concert
. Monuments ( edit ) Signpost near the Clear Lake crash site In June 1988 , a four - foot - tall granite memorial bearing the names of Peterson and the three
entertainers was dedicated outside the Surf Ballroom with Peterson 's widow , parents , and sister in attendance ; the event marked the first time that the
families of Holly , Richardson , Valens , and Peterson had gathered together . In 1989 , Ken Paquette , a Wisconsin fan of the 1950s era , made a stainless -
steel monument that depicts a guitar and a set of three records bearing the names of the three performers killed in the accident . The monument is on private
farmland , about ⁄ mi ( 0.40 km ) west of the intersection of 315th Street and Gull Avenue , 5 mi ( 8.0 km ) north of Clear Lake .
</item 9>

<item 10>
The Flight of the Phoenix (1965 film)
Watson ( Ronald Fraser ) of the British Army ; Dr. Renaud ( Christian Marquand ) , a physician ; Heinrich Dorfmann ( Hardy Krüger ) , a German aeronautical
engineer ; and an oil company accountant named Standish ( Dan Duryea ) . There are also several oil workers , including Trucker Cobb ( Ernest Borgnine ) , a
mentally - disturbed foreman ; Ratbags Crow ( Ian Bannen ) , a mean - spirited , sardonic Scot ; Carlos ( Alex Montoya ) and his pet monkey ; and Gabriel (
Gabriele Tinti ) . A sudden sandstorm disables the engines , forcing Towns to crash - land in the desert . As the aircraft careens to a stop , several oil drums
and oil drilling tools break loose and severely injure Gabriel 's leg . Two other workers are killed . The radio is unusable , but the survivors are too far off
- course to be found and rescued . They have a large quantity of dates for food , but their water will last for only ten to fifteen days even if they avoid
physical exertion .
</item 10>

<item 11>
The Day the Music Died
The rest of the party would have picked him up in Moorhead , saving him the journey in the bus and leaving him time to get some rest . Flight arrangements (
edit ) A V - tailed Bonanza similar to N3794N , the accident aircraft Surf Ballroom manager Anderson called Hubert Jerry Dwyer ( 1930 - 2016 ) , owner of the
Dwyer Flying Service , a company in Mason City , Iowa , to charter the plane to fly to Hector Airport in Fargo , the closest one to Moorhead . Flight
arrangements were made with Roger Peterson , a 21 - year - old local pilot described as a `` young married man who built his life around flying '' . The flying
service charged a fee of $36 per passenger for the flight on the 1947 single - engined , V - tailed Beechcraft 35 Bonanza ( registration N3794N ) , which could
seat three passengers plus the pilot . A popular misconception , originating from Don McLean 's eponymous song about the crash , was that the plane was called
American Pie . In fact , no record exists of any name ever having been given to N3794N .
</item 11>

<item 12>
The Day the Music Died
Official investigation ( edit ) The wreckage of N3794N as found by the authorities on the morning of the accident The official investigation was carried out by
the Civil Aeronautics Board ( CAB , precursor to the NTSB ) . It emerged that pilot Roger Peterson had over four years of flying experience , of which one with
Dwyer Flying Service , and had accumulated 711 flying hours , of which 128 on Bonanzas . He had also logged 52 hours of instrument flying training , although
had passed only his written examination , and was not yet qualified to operate in weather that required flying solely by reference to instruments . He and Dwyer
Flying Service itself were certified to operate only under visual flight rules , which essentially require that the pilot must be able to see where he is going
. However , on the night of the accident , visual flight would have been virtually impossible due to the low clouds , the lack of a visible horizon , and the
absence of ground lights over the sparsely populated area .
</item 12>

<item 13>
The Day the Music Died
His grave site is located at coordinates N 42 39.189 W 095 13.996 . Peterson 's parents later received condolence letters from the families of Holly and Valens
. Films ( edit ) The accident is mentioned in the biographical film The Buddy Holly Story ( 1978 ) . The accident is also depicted in the Ritchie Valens biopic
La Bamba ( 1987 ) . Memorial concerts ( edit ) Fans of Holly , Valens , and Richardson have been gathering for annual memorial concerts at the Surf Ballroom in
Clear Lake since 1979 . The 50th - anniversary concert took place on February 2 , 2009 , with Delbert McClinton , Joe Ely , Wanda Jackson , Los Lobos , Los
Lonely Boys , Chris Montez , Bobby Vee , Graham Nash , Peter and Gordon , Tommy Allsup , and a house band featuring Chuck Leavell , James `` Hutch '' Hutchinson
, Bobby Keys , and Kenny Aronoff .
</item 13>

<item 14>
The Day the Music Died
The request was made by L.J. Coon , a retired pilot from New England who felt that the conclusion of the 1959 investigation was inaccurate . Coon suspected a
possible failure of the right rudder , or a problem with the fuel system , as well as a possible improper weight distribution . Coon also argued that Peterson
may have tried to land the plane and that his efforts should be recognized . In April 2015 , the NTSB declined the request , citing that the evidence presented
by Coon was insufficient to merit the reconsideration of the original findings . Legacy ( edit ) Notification of victims ' families ( edit ) Following the
miscarriage suffered by Holly 's wife and the circumstances in which she was informed of his death , a policy was later adopted by authorities not to disclose
victims ' names until after their families have been informed . Memorials ( edit ) A memorial service for Roger Peterson was held at Redeemer Lutheran Church ,
Ventura , Iowa , on February 5 . A funeral was held the next day at St. Paul Lutheran Church in his hometown of Alta ; Peterson was buried in Buena Vista
Memorial Cemetery in nearby Storm Lake .
</item 14>

<item 15>
The Day the Music Died
Don McLean later addressed the accident in his song `` American Pie '' ( 1971 ) , dubbing it `` the Day the Music Died '' , which for McLean symbolized the ``
loss of innocence '' of the early rock - and - roll generation . See also ( edit ) Aviation portal Iowa portal Rock and Roll portal Patsy Cline plane crash
Stevie Ray Vaughan helicopter crash Bill Graham helicopter crash Randy Rhoads plane crash 1969 Newton Cessna 172 crash Lynyrd Skynyrd plane crash References (
edit ) ^ Jump up to : Suddath , Claire ( February 3 , 2009 ) . `` The Day the Music Died '' . Time . Retrieved April 29 , 2015 . Jump up ^ Everitt 2004 , p. 10
. ^ Jump up to : http://www.startribune.com/buddy-holly-the-tour-from-hell/38282249/ ^ Jump up to : Everitt 2004 , p. 13 . Jump up ^ `` Connection to Buddy
Holly Death '' . WeGoNews.com . Retrieved February 3 , 2011 .
</item 15>

<item 16>
The Day the Music Died
Jump up ^ Bream , Jon ( February 3 , 2009 ) . `` Fans Pack Surf Ballroom for Tribute to Buddy Holly , Ritchie Valens and the Big Bopper '' . CMT News .
Retrieved February 2 , 2013 . Jump up ^ Coffey , Joe ( February 5 , 2009 ) . `` Holly , Valens , Richardson Remembered : 50 Winters Later '' . Premier Guitar .
Retrieved February 2 , 2013 . Jump up ^ Jordan , Jennifer ( April 11 , 2007 ) . `` The Day the Music Died '' . Articles Tree . Archived from the original on
February 7 , 2012 . Retrieved January 30 , 2009 . Jump up ^ Jordan , Jennifer ( February 2 , 2009 ) . `` Memorial to Buddy Holly pilot dedicated at crash site
'' . Des Moines Register . Retrieved April 14 , 2009 . Jump up ^ `` Clear Lake , Iowa : Buddy Holly Crash Site '' . RoadsideAmerica.com . Retrieved June 25 ,
2011 .
</item 16>

<item 17>
The Day the Music Died
Mason City , Iowa Registration N3794N Flight origin Mason City Municipal Airport , Iowa Destination Hector Airport , North Dakota On February 3 , 1959 , rock
and roll musicians Buddy Holly , Ritchie Valens , and J.P. `` The Big Bopper '' Richardson were killed in a plane crash near Clear Lake , Iowa , together with
pilot Roger Peterson . The event later became known as `` The Day the Music Died '' , after singer - songwriter Don McLean referred to it as such in his 1971
song `` American Pie '' . At the time , Holly and his band , consisting of Waylon Jennings , Tommy Allsup , and Carl Bunch , were playing on the `` Winter Dance
Party '' tour across the United States Midwest . Rising artists Valens and Richardson had joined the tour , as well . The long journeys between venues on board
the cold , uncomfortable tour buses adversely affected the performers , with cases of flu and even frostbite . After stopping at Clear Lake to perform , and
frustrated by such conditions , Holly chose to charter a plane to reach their next venue in Moorhead , Minnesota .
</item 17>

<item 18>
Passengers of the RMS Titanic
Frank M. Warren , Sr . George Dennick Wick George Dunton Widener Harry Elkins Widener Duane Williams George Henry Wright Roderick Chisholm Survivors ( last
living ) Rhoda Abbott Trevor Allison Lillian Asplund Madeleine Astor Ruth Becker Lawrence Beesley Karl Behr Dickinson Bishop Mauritz Håkan Björnström -
Steffansson Elsie Bowerman Francis Browne Margaret `` Molly '' Brown Daniel Buckley Alden Caldwell Helen Churchill Candee Charlotte Drake Cardeza Lucile Carter
Gladys Cherry Millvina Dean Margaret Devaney Sir Cosmo Duff - Gordon Lucy , Lady Duff - Gordon Ethel Flora Fortune Dorothy Gibson Archibald Gracie IV Frank John
William Goldsmith Edith Haisman Henry S. Harper Eva Hart Margaret Bechstein Hays Masabumi Hosono J. Bruce Ismay Eleanor Ileen Johnson Louise Laroche Louise Kink
Margaret Mannion Michel Marcel Navratil Alfred Nourney Arthur Godfrey Peuchen Winnifred Quick Marjorie Newell Robb Edith Rosenbaum Noël Leslie ,
</item 18>

<item 19>
The Day the Music Died
High Compilation albums Ritchie Valens Memorial Album Ritchie Valens . His Greatest Hits Volume 2 History of Ritchie Valens The Best of Ritchie Valens Songs ``
Donna '' `` Bony Moronie '' `` La Bamba '' `` Bluebirds over the Mountain '' `` We Belong Together '' Related Del - Fi Records Chicano rock Bob Keane The Day
the Music Died ( 1959 plane crash ) La Bamba ( film ) ← 1958 Aviation accidents and incidents in 1959 ( 1959 ) 1960 → Jan 8 Southeast Airlines Flight 308 Jan 11
Lufthansa Flight 502 Feb 3 American Airlines Flight 320 Feb 3 Clear Lake crash ( `` The Day the Music Died '' ) Feb 17 Turkish Airlines Gatwick crash Apr 23 Air
Charter Turkey crash May 12 Capital Airlines Flight 75 Jun 26 TWA Flight 891 Jun 30 Okinawa F - 100 crash Aug 15 American Airlines Flight 514 Aug 19 Transair
Douglas Dakota accident Sep 24 TAI Flight 307 Sep 29 Braniff Flight 542 Oct 30 Piedmont Airlines Flight 349 Nov 16 National Airlines Flight 967 Nov 21 Ariana
Afghan Airlines Flight 202 Retrieved from `` https://en.
</item 19>

<item 20>
The Day the Music Died
External links ( edit ) Wikimedia Commons has media related to The Day the Music Died . Wikisource has original text related to this article : Aircraft Accident
Report for Buddy Holly 's crash February 3 , 1959 front page of the Mason City Globe - Gazette , via Newspapers.com fiftiesweb.com The Day the Music Died
Bakotopia Magazine 's 50th Anniversary memorial article 1959 : Buddy Holly killed in air crash Voices of Oklahoma interview with Tommy Allsup . First person
interview conducted with Tommy Allsup on September 8 , 2011 . Original audio and transcript archived with Voices of Oklahoma oral history project . Buddy Holly
The Crickets Singles `` Love Me '' `` That 'll Be the Day '' `` Words of Love '' ( b / w `` Mailman , Bring Me No More Blues '' ) `` Peggy Sue '' ( b / w ``
Everyday '' ) `` Oh , Boy ! ''
</item 20>
=== END ITEM id=96ccab5205566765 ===

=== ITEM id=ce3e9ca48caaeb9e ===
Gold sentences and facts:
Sentence 0: The poem survives in a single manuscript , the Cotton Nero A.x. , which also includes three religious narrative poems : Pearl , Purity and Patience . All are thought to have been written by the same unknown author , dubbed the `` Pearl Poet '' or `` Gawain Poet '' , since all four are written in a North West Midland dialect of Middle English .
  Fact 0.0: The poem survives in a single manuscript, the Cotton Nero A.x.
  Fact 0.1: The Cotton Nero A.x. manuscript also includes three religious narrative poems: Pearl, Purity and Patience.
  Fact 0.2: Pearl, Purity and Patience are thought to have been written by the same unknown author.
  Fact 0.3: The unknown author is dubbed the 'Pearl Poet' or 'Gawain Poet'.
  Fact 0.4: The 'Pearl Poet' or 'Gawain Poet' name is given because all four poems are written in a North West Midland dialect of Middle English.
  Fact 0.5: All four poems are written in a North West Midland dialect of Middle English.

Retrieved items:
<item 1>
Sir Gawain and the Green Knight
JSTOR 462158 . Jump up ^ Arthur , pp. 121 -- 123 . Jump up ^ Frye , Northrop . Anatomy of Criticism , p. 186 . ISBN 0 - 691 - 01298 - 9 ^ Jump up to : Markman ,
Alan M. `` The Meaning of Sir Gawain and the Green Knight '' . PMLA . ( September 1957 ) 72.4 pp. 574 -- 586 Jump up ^ Sir Gawain and the Green Knight , second
edition . Ed . J.R.R. Tolkien and E.V. Gordon , 1925 , note to lines 2514ff . ASIN B000IPU84U Jump up ^ The Norton Anthology of English Literature , eighth
edition , Vol . BEd Stephen Greenblatt . New York , London : W.W. Norton and Co. , 2006 , p. 213 ( footnote ) . ISBN 0 - 393 - 92833 - 0 Jump up ^ Sir Gawain
and the Green Knight , line 2529 .
</item 1>

<item 2>
Sir Gawain and the Green Knight
722 . ^ Jump up to : Hulbert , J.R. `` Syr Gawayn and the Grene Knyzt ( Concluded ) '' . Modern Philology. ( April 1916 ) 13.12 pp. 689 -- 730 . Jump up ^
Jackson , I. `` Sir Gawain 's Coat of Arms . '' The Modern Language Review . ( January 1920 ) 15.1 pp. 77 -- 79 . Jump up ^ Arthur , pp. 33 -- 34 . ^ Jump up to
: Arthur , p. 34 . Jump up ^ Arthur , p. 35 . Jump up ^ Cooke , Jessica ( 1998 ) . `` The Lady 's ' Blushing ' Ring in Sir Gawain and the Green Knight '' . The
Review of English Studies . 49 ( 193 ) : 1 -- 8 . doi : 10.1093 / res / 49.193. 1 . Jump up ^ Andrew , Malcolm ; Ronald Waldron ( 1996 ) . The Poems of the
Pearl Manuscript .
</item 2>

<item 3>
Sir Gawain and the Green Knight
`` King Arthur and King Cornwall '' . In Sir Gawain : Eleven Romances and Tales . Western Michigan University Medieval Institute Publications , 2000 . p. 427 .
ISBN 1 - 879288 - 59 - 1 ^ Jump up to : Lasater , Alice E. Spain to England : A Comparative Study of Arabic , European , and English Literature of the Middle
Ages . University Press of Mississippi , 1974 . ISBN 0 - 87805 - 056 - 6 Jump up ^ Rix , Michael M. `` A Re-Examination of the Castleton Garlanding '' .
Folklore . ( June 1953 ) 64.2 pp. 342 -- 344 Jump up ^ Buchanan , Alice ( June 1932 ) . `` The Irish Framework of Sir Gawain and the Green Knight '' . PLMA. 47
( 2 ) : 315 -- 338 . doi : 10.2307 / 457878 . Jump up ^ . Friedman , Albert B. Morgan le Fay in Sir Gawain and the Green Knight . Medieval Academy of America .
</item 3>

<item 4>
The references document extensive scholarship on *Sir Gawain and the Green Knight*: editions, translations, sources and analogues, and studies of its structure,
symbolism, hunting scenes, virtue, Christian and Roman traditions, gender, courtly love, and Morgan le Fay. They also cover feminist, queer, and postcolonial
readings, textual performance, the poem’s landscape and locations, and related Gawain romances. Cited works include studies by Kittredge, Burrow, Tolkien, and
numerous
</item 4>

<item 5>
Sir Gawain and the Green Knight
The Yearbook of English Studies . 3 : 1 -- 9 . doi : 10.2307 / 3506850 . Jump up ^ The `` hyndez '' ( hinds ) first described in the poem are probably from red
deer , a species with large antlers like the American elk , while the subsequent `` dos and of oþer dere '' ( does and other deer ) likely refer to the smaller
fallow deer . ( Ong , Walter J. `` The Green Knight 's Harts and Bucks '' . Modern Language Notes . ( December 1950 ) 65.8 pp. 536 -- 539 . ) Jump up ^ Cawley ,
A.C. ' Pearl , Sir Gawain and the Green Knight ' : `` ... the Green Knight , alias Sir Bertilak , is an immensely vital person who is closely associated with
the life of nature : his greenness , the birds and flies of his decorative embroidery , his beard as great as a bush , the holly branch in his hand , the energy
he displays as a huntsman - all give him kinship with the physical world outside the castle . ''
</item 5>

<item 6>
*Sir Gawain and the Green Knight*, an anonymous late-14th-century alliterative Arthurian romance preserved in the Cotton Nero A.x manuscript, follows Gawain’s
beheading challenge and tests at Bertilak’s castle. He conceals a protective green girdle, earning only a light wound but exposing fear and imperfect honor. The
poem explores chivalry, faith, temptation, nature, gender, and cultural identity; its pentangle, colors, games, and seasons invite varied
</item 6>

<item 7>
Sir Gawain and the Green Knight
Online : The Carle of Carlisle . Jump up ^ Kittredge , George Lyman . A Study of Sir Gawain and the Green Knight . Harvard University Press , 1960 . p. 76 .
ASIN B0006AWBXS Jump up ^ Kittredge , p. 83 Jump up ^ `` Sir Gawain and the Green Knight '' . Sir Gawain and the Green Knight , Pearl , Sir Orfeo . Translated
by J.R.R. Tolkien , New York : Ballantine Books , 1975 . 92 . Jump up ^ Burrow , J.A. A Reading of Sir Gawain and the Green Knight . London : Kegan Paul Ltd. ,
1965 . p. 162 . ISBN 0 - 7100 - 8695 - 4 ^ Jump up to : Burnley , J.D. ( 1973 ) . `` The Hunting Scenes in ' Sir Gawain and the Green Knight ' `` '' . The
Yearbook of English Studies . 3 : 1 -- 9 .
</item 7>

<item 8>
Sir Gawain and the Green Knight
Other modern translations include those by Larry Benson , Brian Stone , James Winny , Helen Cooper , W.S. Merwin , Jacob Rosenberg , William Vantuono , Joseph
Glaser , Bernard O'Donoghue , John Gardner , and Francis Ingledew . A new and illustrated translation of the work by illustrator and historian Michael Smith is
currently being crowdsourced by publisher Unbound with a planned publication date of 2018 . Sword of the Valiant ( 1984 ) , one of two film adaptations ,
starring Sean Connery as the Green Knight Film and television ( edit ) The poem has been adapted to film twice , on both occasions by writer - director Stephen
Weeks : first as Gawain and the Green Knight in 1973 and again in 1984 as Sword of the Valiant : The Legend of Sir Gawain and the Green Knight , featuring Miles
O'Keeffe as Gawain and Sean Connery as the Green Knight . Both films have been criticised for deviating from the poem 's plot . Also , Bertilak and the Green
Knight are never connected .
</item 8>

<item 9>
*Sir Gawain and the Green Knight* is a medieval chivalric romance preserved in the Cotton Nero A.x. manuscript alongside *Pearl*, *Purity*, and *Patience*. At
Arthur’s New Year feast, Gawain accepts a beheading challenge: he strikes the mysterious Green Knight, then must receive a return blow a year and a day later.
Tested at Lord Bertilak’s castle by its lady, Gawain struggles to uphold chivalry, loyalty, and honour.
</item 9>

<item 10>
Sir Gawain and the Green Knight
`` The Green and the Gold : The Major Theme of Gawain and the Green Knight '' . College English . ( November 1958 ) 20.2 pp. 61 -- 65 . doi : 10.2307 / 372161
Jump up ^ Williams , Margaret . The Pearl Poet , His Complete Works . Random House , 1967 . ASIN B0006BQEJY Jump up ^ Lewis , John S. `` Gawain and the Green
Knight '' . College English . ( October 1959 ) 21.1 pp. 50 -- 51 ^ Jump up to : Besserman , Lawrence . `` The Idea of the Green Knight '' . ELH . ( Summer 1986
) 53.2 The Johns Hopkins University Press . pp. 219 -- 239 . Jump up ^ Hahn , Thomas . `` The Greene Knight '' . In Sir Gawain : Eleven Romances and Tales .
Western Michigan University Medieval Institute Publications , 2000 p. 314 . ISBN 1 - 879288 - 59 - 1 Jump up ^ Hahn , Thomas .
</item 10>

<item 11>
Sir Gawain and the Green Knight
Retrieved 2016 - 03 - 01 . External links ( edit ) Find more aboutSir Gawain and the Green Knightat Wikipedia 's sister projects Definitions from Wiktionary
Media from Wikimedia Commons News from Wikinews Quotations from Wikiquote Texts from Wikisource Learning resources from Wikiversity Online texts High -
resolution , full - sized scan of entire manuscript Sir Gawain and the Green Knight at Archive.org JRR Tolkien and EV Gordon 's Edition The poem in Middle
English Sir Gawain and the Green Knight public domain audiobook at LibriVox ( various translations ) Google Books results General information The Gawain / Pearl
Poet from the University of Calgary The Camelot Project Info on Sir Gawain Luminarium SGGK Website Oxford Bibliographies : Bibliography on Sir Gawain and the
Green Knight BBC documentary tour of locations thought to be found in the poem ... Holywell , the River Mersey , the ' Wild Wirral ' , the Peak District , the
Roaches , and Lud Chapel Sir Gawain Introduction - Article introducing various translations and adaptations of Sir Gawain The Pearl Poet Works Sir Gawain and
the Green Knight Pearl Patience Cleanness St.
</item 11>

<item 12>
Sir Gawain and the Green Knight
It is an important example of a chivalric romance , which typically involves a hero who goes on a quest which tests his prowess , and it remains popular to this
day in modern English renderings from J.R.R. Tolkien , Simon Armitage , and others , as well as through film and stage adaptations . It describes how Sir Gawain
, a knight of King Arthur 's Round Table , accepts a challenge from a mysterious `` Green Knight '' who challenges any knight to strike him with his axe if he
will take a return blow in a year and a day . Gawain accepts and beheads him with his blow , at which the Green Knight stands up , picks up his head , and
reminds Gawain of the appointed time . In his struggles to keep his bargain , Gawain demonstrates chivalry and loyalty until his honour is called into question
by a test involving Lady Bertilak , the lady of the Green Knight 's castle . The poem survives in a single manuscript , the Cotton Nero A.x. , which also
includes three religious narrative poems : Pearl , Purity and Patience .
</item 12>

<item 13>
Sir Gawain and the Green Knight
doi : 10.5406 / jenglgermphil. 111.4. 0535 . Jump up ^ Hirsch , Edward ( 16 December 2007 ) . `` A Stranger in Camelot '' . The New York Times . p. 7.1 .
Retrieved 16 March 2010 . Jump up ^ Armitage , Simon ( 2007 ) . Sir Gawain and the Green Knight : A New Verse Translation . New York : Norton . ISBN 978 - 0 -
393 - 06048 - 5 . Jump up ^ Mills , Maldwyn ( 1991 ) . `` Review '' . The Yearbook of English Studies . 21 : 336 -- 337 . Jump up ^ `` Sir Gawain and the Green
Knight '' . BBC Four . 17 August 2010 . Retrieved 5 August 2012 . Jump up ^ Stone , Brian ( 1974 ) . Sir Gawain and the Green Knight . Penguin . p. 138 .
</item 13>

<item 14>
Sir Gawain and the Green Knight
Erkenwald Characters Green Knight Lady Bertilak Poetic style Bob and wheel Alliterative verse Wikiquote Wikisource texts ( hide ) Sir Gawain and the Green
Knight by Pearl Poet Characters Green Knight Gawain Lady Bertilak Guinevere Morgan le Fay Caradoc Film Gawain and the Green Knight ( 1973 ) Sword of the Valiant
( 1984 ) Literature The Squire , His Knight , and His Lady The Hollowing Opera Gawain Related The Greene Knight Honi soit qui mal y pense VIAF : 174581151 LCCN
: n79068347 GND : 4125015 - 1 SUDOC : 028245075 BNF : cb12012068r ( data ) Retrieved from `` https://en.wikipedia.org/w/index.
</item 14>

<item 15>
*Sir Gawain and the Green Knight* is an anonymous late-14th-century Middle English Arthurian romance, probably by the “Pearl Poet,” whose identity remains
uncertain. Its 2,530 alliterative lines combine the beheading game and exchange-of-winnings motifs, drawing on British folklore and French chivalric tradition.
The Green Knight may symbolize the Green Man or Christ. Themes include temptation, honesty, nature, and chivalry. After Gawain’s adventure
</item 15>

<item 16>
Sir Gawain and the Green Knight
Sir Gawain and the Green Knight - wikipedia Sir Gawain and the Green Knight Jump to : navigation , search For the 1973 film adaptation , see Gawain and the
Green Knight ( film ) . Sir Gawain and the Green Knight First page of survived manuscript , circa 14th century . Author Anonymous Country Kingdom of England
Language Middle English Genre Poem , chivalric romance , Arthurian and alliterative verse . Publication date 14th century Sir Gawain and the Green Knight (
Middle English : Sir Gawayn and þe Grene Knyȝt ) is a late 14th - century Middle English chivalric romance . It is one of the best known Arthurian stories ,
with its plot combining two types of folklore motifs , the beheading game and the exchange of winnings . The Green Knight is interpreted by some as a
representation of the Green Man of folklore and by others as an allusion to Christ . Written in stanzas of alliterative verse , each of which ends in a rhyming
bob and wheel , it draws on Welsh , Irish , and English stories , as well as the French chivalric tradition .
</item 16>

<item 17>
The references document scholarship and adaptations of *Sir Gawain and the Green Knight*. Studies examine the poem’s “year and a day” convention, hunting and
deer, the Green Knight’s connection to nature, seasonal and apocalyptic imagery, symbolism of green and gold, gifts, and games. The list also includes editions,
translations, reviews, a BBC program, theatrical productions, and musical works, including operas by Richard Blackford and others.
</item 17>

<item 18>
Sir Gawain and the Green Knight
`` Morgan le Fay in Sir Gawain and the Green Knight . '' Speculum . Vol. 35 , No. 2 ( Apr 1960 ) pp. 260 -- 274 Jump up ^ Hahn , Thomas . `` The Greene Knight
'' . In Sir Gawain : Eleven Romances and Tales . Western Michigan University Medieval Institute Publications , 2000 . ISBN 1 - 879288 - 59 - 1 . Full text : The
Greene Knight Jump up ^ Hahn , Thomas . `` The Turke and Sir Gawain '' . In Sir Gawain : Eleven Romances and Tales . Western Michigan University Medieval
Institute Publications , 2000 . ISBN 1 - 879288 - 59 - 1 . Online : The Turke and Sir Gawain . Jump up ^ Hahn , Thomas . `` The Carle of Carlisle '' , in Sir
Gawain : Eleven Romances and Tales . Western Michigan University Medieval Institute Publications , 2000 . ISBN 1 - 879288 - 59 - 1 . Online : The Carle of
Carlisle .
</item 18>

<item 19>
Sir Gawain and the Green Knight
( 1980 ) . Christopher Tolkien , ed . Sir Gawain and the Green Knight , Pearl , and Sir Orfeo . Random House . ISBN 978 - 0 - 345 - 27760 - 2 . Jump up ^ White
, Michael ( 2003 ) . Tolkien : A Biography . New American Library . ISBN 0 - 451 - 21242 - 8 . Jump up ^ Farley , Frank E. ( 1930 ) . `` Rev. of Banks , Sir
Gawain , and Andrew , Sir Gawain '' ( PDF ) . Speculum. 5 ( 2 ) : 222 -- 24 . doi : 10.2307 / 2847870 . JSTOR 2847870 . Jump up ^ Baragona , Alan ( 2012 ) . ``
Rev. of Howes , Borroff , Sir Gawain and the Green Knight '' . Journal of English and Germanic Philology. 111 ( 4 ) : 535 -- 38 . doi : 10.5406 / jenglgermphil.
</item 19>

<item 20>
Sir Gawain and the Green Knight
6 Homoerotic interpretations 8 Modern adaptations 8.1 Books 8.2 Film and television 8.3 Theatre 8.4 Opera 9 References 10 External links Synopsis ( edit ) Sir
Gawain and the Green Knight ( from original manuscript , artist unknown ) In Camelot on New Year 's Day , King Arthur 's court is exchanging gifts and waiting
for the feasting to start when the king asks first to see or hear of an exciting adventure . A gigantic figure , entirely green in appearance and riding a green
horse , rides unexpectedly into the hall . He wears no armour but bears an axe in one hand and a holly bough in the other . Refusing to fight anyone there on
the grounds that they are all too weak to take him on , he insists he has come for a friendly `` Christmas game '' : someone is to strike him once with his axe
on condition that the Green Knight may return the blow in a year and a day . The splendid axe will belong to whoever takes him on .
</item 20>
=== END ITEM id=ce3e9ca48caaeb9e ===
