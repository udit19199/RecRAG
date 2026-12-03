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

=== ITEM id=c346734764468643 ===
Gold sentences and facts:
Sentence 0: In May 1601, King James VI of Scotland attended the General Assembly of the Church of Scotland at St Columba's Church in Burntisland, Fife, at which proposals were put forward for a new translation of the Bible into English. Two years later, he ascended to the throne of England as King James I of England.
  Fact 0.0: In May 1601, King James VI of Scotland attended the General Assembly of the Church of Scotland.
  Fact 0.1: That General Assembly was held at St Columba's Church in Burntisland, Fife.
  Fact 0.2: At that General Assembly, proposals were put forward for a new translation of the Bible into English.
  Fact 0.3: Two years later, James VI ascended to the throne of England as King James I of England.
Sentence 1: Kingdom of Denmark -- Christian IV (1588 -- 1648) Duchy of Schleswig -- Christian IV (1588 -- 1648) and John Adolphus (1590 -- 1616) in condominial rule Christian IV (1588 -- 1648) and Frederick III (1616 -- 1659) in condominial rule England - James I, King of England (1603 -- 1625) France - Louis XIII, King of France (1610 -- 1643) Holy Roman Empire -- Matthias, Holy Roman Emperor (1612 -- 1619) Bremen, Prince - Archbishopric -- John Frederick, Lutheran Administrator of the Prince - Archbishopric (1596 -- 1634) Holstein, Duchy -- Christian IV (1588 -- 1648) and John Adolphus (1590 -- 1616) in condominial rule Christian IV (1588 -- 1648) and Frederick III (1616 -- 1659) in condominial rule Prince - Bishopric of Lübeck -- John Frederick, Lutheran Administrator of the Prince - Bishopric (1607 -- 1634) Ottoman (Turkish) Empire -- Ahmed I, Ottoman Sultan (1603 -- 1617) Poland - Sigismund III Vasa, King of Poland (1587 -- 1632) Russia - Michael I, Tsar of Russia (1613 -- 1645) Kingdom of Scotland -- James VI (1587 -- 1625) Kingdom of Spain and Kingdom of Portugal and the Algarves -- Philip III of Spain and II of Portugal (1598 -- 1621) Sweden - Gustavus Adolphus (1611 -- 1632) United Provinces Estates of Friesland, Groningen, Guelders, Holland, Overijssel, Utrecht, Zeeland (1581 -- 1795) Stadtholder - Maurice of Nassau, Prince of Orange, Stadtholder of Gelre, Holland, Overijssel, Utrecht and Zeeland (1585 -- 1625) Grand Pensionary of Holland - Johan van Oldenbarnevelt (1586 -- 1619) Republic of Venice -- Giovanni Bembo, Doge of Venice (1615 -- 1618)
  Fact 1.0: Kingdom of Denmark was ruled by Christian IV (1588–1648).
  Fact 1.1: Duchy of Schleswig was ruled by Christian IV (1588–1648) and John Adolphus (1590–1616) in condominial rule.
  Fact 1.2: Duchy of Schleswig was ruled by Christian IV (1588–1648) and Frederick III (1616–1659) in condominial rule.
  Fact 1.3: England was ruled by James I, King of England (1603–1625).
  Fact 1.4: France was ruled by Louis XIII, King of France (1610–1643).
  Fact 1.5: Holy Roman Empire was ruled by Matthias, Holy Roman Emperor (1612–1619).
  Fact 1.6: Bremen Prince-Archbishopric was ruled by John Frederick, Lutheran Administrator (1596–1634).
  Fact 1.7: Duchy of Holstein was ruled by Christian IV (1588–1648) and John Adolphus (1590–1616) in condominial rule.
  Fact 1.8: Duchy of Holstein was ruled by Christian IV (1588–1648) and Frederick III (1616–1659) in condominial rule.
  Fact 1.9: Prince-Bishopric of Lübeck was ruled by John Frederick, Lutheran Administrator (1607–1634).
  Fact 1.10: Ottoman (Turkish) Empire was ruled by Ahmed I, Ottoman Sultan (1603–1617).
  Fact 1.11: Poland was ruled by Sigismund III Vasa, King of Poland (1587–1632).
  Fact 1.12: Russia was ruled by Michael I, Tsar of Russia (1613–1645).
  Fact 1.13: Kingdom of Scotland was ruled by James VI (1587–1625).
  Fact 1.14: Kingdom of Spain and Kingdom of Portugal and the Algarves were ruled by Philip III of Spain and II of Portugal (1598–1621).
  Fact 1.15: Sweden was ruled by Gustavus Adolphus (1611–1632).
  Fact 1.16: United Provinces had Estates of Friesland, Groningen, Guelders, Holland, Overijssel, Utrecht and Zeeland (1581–1795).
  Fact 1.17: The Stadtholder was Maurice of Nassau, Prince of Orange, Stadtholder of Gelre, Holland, Overijssel, Utrecht and Zeeland (1585–1625).
  Fact 1.18: The Grand Pensionary of Holland was Johan van Oldenbarnevelt (1586–1619).
  Fact 1.19: Republic of Venice was ruled by Giovanni Bembo, Doge of Venice (1615–1618).

Retrieved items:
<item 1>
Bible translations into English
The first complete Roman Catholic Bible in English was the Douay -- Rheims Bible, of which the New Testament portion was published in Rheims in 1582 and the Old
Testament somewhat later in Douay in Gallicant Flanders. The Old Testament was completed by the time the New Testament was published, but due to extenuating
circumstances and financial issues was not published until nearly three decades later, in two editions, the first released in 1609, and the rest of the OT in
1610. In this version, the seven deuterocanonical books are mingled with the other books, rather than kept separate in an appendix.
</item 1>

<item 2>
List of state leaders in 1616
Kingdom of Denmark -- Christian IV (1588 -- 1648) Duchy of Schleswig -- Christian IV (1588 -- 1648) and John Adolphus (1590 -- 1616) in condominial rule
Christian IV (1588 -- 1648) and Frederick III (1616 -- 1659) in condominial rule England - James I, King of England (1603 -- 1625) France - Louis XIII, King of
France (1610 -- 1643) Holy Roman Empire -- Matthias, Holy Roman Emperor (1612 -- 1619) Bremen, Prince - Archbishopric -- John Frederick, Lutheran Administrator
of the Prince - Archbishopric (1596 -- 1634) Holstein, Duchy -- Christian IV (1588 -- 1648) and John Adolphus (1590 -- 1616) in condominial rule Christian IV
(1588 -- 1648) and Frederick III (1616 -- 1659) in condominial rule Prince - Bishopric of Lübeck -- John Frederick,
</item 2>

<item 3>
King James Version
In May 1601, King James VI of Scotland attended the General Assembly of the Church of Scotland at St Columba's Church in Burntisland, Fife, at which proposals
were put forward for a new translation of the Bible into English. Two years later, he ascended to the throne of England as King James I of England.
</item 3>

<item 4>
Bible translations into English
Early Modern English Bible translations are of between about 1500 and 1800, the period of Early Modern English. This, the first major period of Bible
translation into the English language, began with the introduction of the Tyndale Bible. The first complete edition of his New Testament was in 1526. Tyndale
used the Greek and Hebrew texts of the New Testament (NT) and Old Testament (OT) in addition to Jerome's Latin translation. He was the first translator to use
the printing press -- this enabled the distribution of several thousand copies of his New Testament translation throughout England. Tyndale did not complete his
Old Testament translation. The first printed English translation of the whole bible was produced by Miles Coverdale in 1535, using Tyndale's work together with
his own translations from the Latin Vulgate or German text. After much scholarly debate it is concluded that this was printed in Antwerp and the colophon gives
the date as 4th October 1535. This first edition was adapted by Coverdale for his first ``authorised version '', known as the Great Bible, of 1539.
</item 4>

<item 5>
King James Version
It was first printed by Robert Barker, the King's Printer, and was the third translation into English approved by the English Church authorities: The first had
been the Great Bible, commissioned in the reign of King Henry VIII (1535), and the second had been the Bishops' Bible, commissioned in the reign of Queen
Elizabeth I (1568). In January 1604, King James I convened the Hampton Court Conference, where a new English version was conceived in response to the problems
of the earlier translations perceived by the Puritans, a faction of the Church of England. The translation is noted for its ``majesty of style '', and has been
described as one of the most important books in English culture and a driving force in the shaping of the English - speaking world.
</item 5>

<item 6>
Bible translations into English
Other early printed versions were the Geneva Bible (1560), notable for being the first Bible divided into verses; the Bishop's Bible (1568), which was an
attempt by Elizabeth I to create a new authorised version; and the Authorized King James Version of 1611.
</item 6>

<item 7>
Bible translations into English
Partial Bible translations into languages of the English people can be traced back to the late 7th century, including translations into Old and Middle English.
More than 450 translations into English have been written.
</item 7>

<item 8>
Thomas Harrison (translator)
Thomas Harrison (1555, London – 1631) was an English Puritan scholar, a Vice-Master of Trinity College, Cambridge, and one of the translators for the King James
Version of the Bible.
</item 8>

<item 9>
King James Version
The King James Version (KJV), also known as the King James Bible (KJB) or simply the Authorized Version (AV), is an English translation of the Christian Bible
for the Church of England, begun in 1604 and completed / published in 1611. The books of the King James Version include the 39 books of the Old Testament, an
intertestamental section containing 14 books of the Apocrypha, and the 27 books of the New Testament.
</item 9>

<item 10>
Westminster Abbey
Until the 19th century, Westminster was the third seat of learning in England, after Oxford and Cambridge. It was here that the first third of the King James
Bible Old Testament and the last half of the New Testament were translated. The New English Bible was also put together here in the 20th century. Westminster
suffered minor damage during the Blitz on 15 November 1940.
</item 10>
=== END ITEM id=c346734764468643 ===

=== ITEM id=6b5fb4a73b083886 ===
Gold sentences and facts:
Sentence 0: On January 11, 2008, Bank of America announced that it planned to purchase Countrywide Financial for $4.1 billion in stock. On June 5, 2008, Bank of America Corporation announced it had received approval from the Board of Governors of the Federal Reserve System to purchase Countrywide Financial Corporation. Then, on June 25, 2008, Countrywide announced it had received the approval of 69% of its shareholders to the planned merger with Bank of America. On July 1, 2008, Bank of America Corporation completed its purchase of Countrywide Financial Corporation. In 1997, Countrywide had spun off Countrywide Mortgage Investment as an independent company called IndyMac Bank. Federal regulators seized IndyMac on July 11, 2008, after a week - long bank run.
  Fact 0.0: Bank of America announced on January 11, 2008 that it planned to purchase Countrywide Financial for $4.1 billion in stock.
  Fact 0.1: Bank of America Corporation announced on June 5, 2008 that it had received approval from the Board of Governors of the Federal Reserve System to purchase Countrywide Financial Corporation.
  Fact 0.2: On June 25, 2008, Countrywide announced it had received the approval of 69% of its shareholders for the planned merger with Bank of America.
  Fact 0.3: Bank of America Corporation completed its purchase of Countrywide Financial Corporation on July 1, 2008.
  Fact 0.4: In 1997, Countrywide spun off Countrywide Mortgage Investment as an independent company called IndyMac Bank.
  Fact 0.5: Federal regulators seized IndyMac on July 11, 2008.
  Fact 0.6: The IndyMac seizure followed a week-long bank run.
Sentence 1: Boston is an intellectual, technological, and political center but has lost some important regional institutions, including the acquisition of The Boston Globe by The New York Times, and the loss to mergers and acquisitions of local financial institutions such as FleetBoston Financial, which was acquired by Charlotte-based Bank of America in 2004. Boston-based department stores Jordan Marsh and Filene's have both been merged into the Cincinnati–based Macy's. Boston has experienced gentrification in the latter half of the 20th century, with housing prices increasing sharply since the 1990s. Living expenses have risen, and Boston has one of the highest costs of living in the United States, and was ranked the 129th most expensive major city in the world in a 2011 survey of 214 cities. Despite cost of living issues, Boston ranks high on livability ratings, ranking 36th worldwide in quality of living in 2011 in a survey of 221 major cities.
  Fact 1.0: Boston is an intellectual, technological, and political center.
  Fact 1.1: Boston has lost some important regional institutions.
  Fact 1.2: Boston lost the acquisition of The Boston Globe by The New York Times.
  Fact 1.3: Boston lost local financial institutions to mergers and acquisitions, including FleetBoston Financial.
  Fact 1.4: FleetBoston Financial was acquired by Charlotte-based Bank of America in 2004.
  Fact 1.5: Boston-based department stores Jordan Marsh and Filene's have both been merged into the Cincinnati-based Macy's.
  Fact 1.6: Boston has experienced gentrification in the latter half of the 20th century.
  Fact 1.7: Housing prices in Boston have increased sharply since the 1990s.
  Fact 1.8: Living expenses in Boston have risen.
  Fact 1.9: Boston has one of the highest costs of living in the United States.
  Fact 1.10: Boston was ranked the 129th most expensive major city in the world in a 2011 survey of 214 cities.
  Fact 1.11: Despite cost of living issues, Boston ranks high on livability ratings.
  Fact 1.12: Boston ranked 36th worldwide in quality of living in 2011 in a survey of 221 major cities.

Retrieved items:
<item 1>
The Ritz-Carlton Hotel Company
Blackstone Real Estate Acquisitions of New York bought The Ritz - Carlton Boston at auction for $75 million in February 1998. A month later, Marriott
International of Bethesda, Maryland, acquired the hotel from Blackstone for $100 million. Marriott, which franchises and manages Marriott's 325,000 rooms, then
bought The Ritz - Carlton Hotel Co. and rights to The Ritz - Carlton name worldwide from W.B. Johnson for $290 million in a two - part transaction completed in
1998.
</item 1>

<item 2>
Standard Insurance Company
Standard Insurance Company, also branded as The Standard, is an American insurance and financial company which is a subsidiary of StanCorp Financial Group,
headquartered in Portland, Oregon. On July 23, 2015, Meiji Yasuda, a Japanese mutual insurance group, made an offer to purchase Stancorp Financial for $5
billion. The transaction was completed in the first quarter of 2016.
</item 2>

<item 3>
We Buy Any Car
We Buy Any Car Limited Type Limited company Industry Automotive industry Headquarters Farnham, Surrey, United Kingdom Number of locations 210 + branches (2015)
Revenue £557m (2014) Owner BCA Market Place PLC Number of employees 386 (2015) Parent BCA Website www.webuyanycar.com
</item 3>

<item 4>
Bank of America
In 2004, Bank of America announced it would purchase Boston - based bank FleetBoston Financial for $47 billion in cash and stock. By merging with Bank of
America, all of its banks and branches were given the Bank of America logo. At the time of merger, FleetBoston was the seventh largest bank in United States
with $197 billion in assets, over 20 million customers and revenue of $12 billion. Hundreds of FleetBoston workers lost their jobs or were demoted, according to
The Boston Globe.
</item 4>

<item 5>
Bank of America Home Loans
Bank of America Home Loans is the mortgage unit of Bank of America. In 2008, Bank of America purchased the failing Countrywide Financial for $4.1 billion. In
2006, Countrywide financed 20% of all mortgages in the United States, at a value of about 3.5% of United States GDP, a proportion greater than any other single
mortgage lender.
</item 5>

<item 6>
RBC Bank
On June 19, 2011, PNC Financial Services agreed to buy RBC Bank USA from Royal Bank of Canada for $3.45 billion. The sale of RBC Bank closed in March 2012. Upon
acquisition, all RBC Bank branches were rebranded as PNC branches and the RBC Bank brand became dormant for US customers.
</item 6>

<item 7>
Boston
Boston is an intellectual, technological, and political center but has lost some important regional institutions, including the acquisition of The Boston Globe
by The New York Times, and the loss to mergers and acquisitions of local financial institutions such as FleetBoston Financial, which was acquired by
Charlotte-based Bank of America in 2004. Boston-based department stores Jordan Marsh and Filene's have both been merged into the Cincinnati–based Macy's. Boston
has experienced gentrification in the latter half of the 20th century, with housing prices increasing sharply since the 1990s. Living expenses have risen, and
Boston has one of the highest costs of living in the United States, and was ranked the 129th most expensive major city in the world in a 2011 survey of 214
cities. Despite cost of living issues, Boston ranks high on livability ratings, ranking 36th worldwide in quality of living in 2011 in a survey of 221 major
cities.
</item 7>

<item 8>
John W. Henry
John William Henry II (born September 13, 1949) is an American businessman and investor and the founder of John W. Henry & Company, an investment management
firm. He is the principal owner of The Boston Globe, the Boston Red Sox and Liverpool Football Club and co-owner of Roush Fenway Racing. In March 2006, Boston
Magazine estimated Henry's net worth at $1.1 billion but noted that his company had recently experienced difficulties. In November 2012, the company announced
that it would stop managing clients' money by the end of the year, and Henry confirmed that total assets under the firm's management had fallen from $2.5
billion in 2006 to less than $100 million as of late 2012. As of July 2017, Forbes estimated his net worth to be $2.6 billion.
</item 8>

<item 9>
Tanzania
Countrywide, sued by California Attorney General Jerry Brown for "unfair business practices" and "false advertising" was making high cost mortgages "to
homeowners with weak credit, adjustable rate mortgages (ARMs) that allowed homeowners to make interest-only payments". When housing prices decreased, homeowners
in ARMs then had little incentive to pay their monthly payments, since their home equity had disappeared. This caused Countrywide's financial condition to
deteriorate, ultimately resulting in a decision by the Office of Thrift Supervision to seize the lender.
</item 9>

<item 10>
Bank of America Home Loans
On January 11, 2008, Bank of America announced that it planned to purchase Countrywide Financial for $4.1 billion in stock. On June 5, 2008, Bank of America
Corporation announced it had received approval from the Board of Governors of the Federal Reserve System to purchase Countrywide Financial Corporation. Then, on
June 25, 2008, Countrywide announced it had received the approval of 69% of its shareholders to the planned merger with Bank of America. On July 1, 2008, Bank
of America Corporation completed its purchase of Countrywide Financial Corporation. In 1997, Countrywide had spun off Countrywide Mortgage Investment as an
independent company called IndyMac Bank. Federal regulators seized IndyMac on July 11, 2008, after a week - long bank run.
</item 10>
=== END ITEM id=6b5fb4a73b083886 ===

=== ITEM id=2948dbbfb202400b ===
Gold sentences and facts:
Sentence 0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 0.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 0.1: Saudi Arabia is the largest country of Arabia.
  Fact 0.2: Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 0.3: Saudi Arabia lies north of Yemen.
  Fact 0.4: Saudi Arabia has extensive coastlines on the Persian Gulf and the Red Sea.
  Fact 0.5: The coastlines of Saudi Arabia provide great leverage on shipping, especially crude oil, through the Persian Gulf and the Suez Canal.
  Fact 0.6: The Kingdom of Saudi Arabia occupies 80% of the Arabian Peninsula.
  Fact 0.7: Most of Saudi Arabia's boundaries with the United Arab Emirates, Oman, and the Republic of Yemen are undefined.
  Fact 0.8: Because the boundaries are undefined, the exact size of Saudi Arabia remains unknown.
  Fact 0.9: The Republic of Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 0.10: The Saudi government estimates the size of Saudi Arabia at 2,217,949 square kilometres.
  Fact 0.11: Other reputable estimates of the size of Saudi Arabia vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 0.12: Less than 1% of the total area of Saudi Arabia is suitable for cultivation.
  Fact 0.13: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts of Saudi Arabia.
Sentence 1: Before the modern era, it was divided into four distinct regions: Hejaz (Tihamah), Najd (Al - Yamama), Southern Arabia (Hadhramaut) and Eastern Arabia. Hejaz and Najd make up most of Saudi Arabia. Southern Arabia consists of Yemen and some parts of Saudi Arabia (Najran, Jizan, Asir) and Oman (Dhofar). Eastern Arabia consists of the entire coastal strip of the Persian Gulf.
  Fact 1.0: Before the modern era, the area was divided into four distinct regions: Hejaz (Tihamah), Najd (Al - Yamama), Southern Arabia (Hadhramaut), and Eastern Arabia.
  Fact 1.1: Hejaz and Najd make up most of Saudi Arabia.
  Fact 1.2: Southern Arabia consists of Yemen.
  Fact 1.3: Southern Arabia consists of some parts of Saudi Arabia (Najran, Jizan, Asir).
  Fact 1.4: Southern Arabia consists of Oman (Dhofar).
  Fact 1.5: Eastern Arabia consists of the entire coastal strip of the Persian Gulf.
Sentence 2: For much of the region's history a patchwork of tribal rulers controlled most of the area. The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia. From the mid-18th century, imbued with the religious zeal of the Wahhabi Islamic movement, they became aggressively expansionist. Over the following 150 years, the extent of the Al Saud territory fluctuated. However, between 1902 and 1927, the Al Saud leader, Abdulaziz, carried out a series of wars of conquest which resulted in his establishing the Kingdom of Saudi Arabia in 1930.
  Fact 2.0: For much of the region's history, a patchwork of tribal rulers controlled most of the area.
  Fact 2.1: The Al Saud, the Saudi royal family, emerged as minor tribal rulers in Najd in central Arabia.
  Fact 2.2: From the mid-18th century, the Al Saud, imbued with the religious zeal of the Wahhabi Islamic movement, became aggressively expansionist.
  Fact 2.3: Over the following 150 years, the extent of the Al Saud territory fluctuated.
  Fact 2.4: Between 1902 and 1927, the Al Saud leader Abdulaziz carried out a series of wars of conquest.
  Fact 2.5: Those wars of conquest resulted in Abdulaziz establishing the Kingdom of Saudi Arabia in 1930.
Sentence 3: Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل ‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally. The population of Israel was estimated in 2017 to be 8,777,580 people, of whom 74.7% were Jewish, 20.8% Arab and 4.5% others.
  Fact 3.0: Israel, officially the State of Israel, is a country in the Middle East.
  Fact 3.1: Israel is on the southeastern shore of the Mediterranean Sea.
  Fact 3.2: Israel is on the northern shore of the Red Sea.
  Fact 3.3: Israel has land borders with Lebanon to the north.
  Fact 3.4: Israel has a land border with Syria to the northeast.
  Fact 3.5: Israel has a land border with Jordan on the east.
  Fact 3.6: Israel has land borders with the Palestinian territories of the West Bank and the Gaza Strip to the east and west, respectively.
  Fact 3.7: Israel has a land border with Egypt to the southwest.
  Fact 3.8: Israel contains geographically diverse features within its relatively small area.
  Fact 3.9: Tel Aviv is Israel's economy and technology center.
  Fact 3.10: Jerusalem is the seat of government and proclaimed capital of Israel.
  Fact 3.11: The state's sovereignty over East Jerusalem is not recognised internationally.
  Fact 3.12: The population of Israel was estimated in 2017 to be 8,777,580 people.
  Fact 3.13: Of Israel's population in 2017, 74.7% were Jewish.
  Fact 3.14: Of Israel's population in 2017, 20.8% were Arab.
  Fact 3.15: Of Israel's population in 2017, 4.5% were others.

Retrieved items:
<item 1>
Red Sea
The Red Sea (also the Erythraean Sea) is a seawater inlet of the Indian Ocean, lying between Africa and Asia. The connection to the ocean is in the south
through the Bab el Mandeb strait and the Gulf of Aden. To the north lie the Sinai Peninsula, the Gulf of Aqaba, and the Gulf of Suez (leading to the Suez
Canal). The Red Sea is a Global 200 ecoregion. The sea is underlain by the Red Sea Rift which is part of the Great Rift Valley.
</item 1>

<item 2>
Arabian Sea
The Arabian Sea is a region of the northern Indian Ocean bounded on the northeast and east by the Indian Peninsula on the west by Somalia and the Arabian
Peninsula, on the north by Pakistan and Iran and on the South by the Maldives. Historically the sea has been known by other names including the Erythraean Sea
and the Persian Sea. Its total area is 3,862,000 km (1,491,000 sq mi) and its maximum depth is 4,652 metres (15,262 ft). The Gulf of Aden is in the southwest,
connecting the Arabian Sea to the Red Sea through the strait of Bab - el - Mandeb, and the Gulf of Oman is in the northwest, connecting it to the Persian Gulf.
</item 2>

<item 3>
Opening of the North Atlantic Ocean
Rocks from the North Atlantic Igneous Province have been found in Greenland, the Irminger Basin, Faroe Islands, Vøring Plateau (off Norway), Faroe - Shetland
Basin, Hebrides, Outer Moray Firth and Denmark. The supercontinent known as Pangea existed during the late Paleozoic and early Mesozoic eras and began to rift
around 200 million years ago. Pangea had three major phases of breakup. The first major phase began in the Early - Middle Jurassic, taking place between North
America and Africa. The second major phase of breakup began in the Early Cretaceous. The South Atlantic Ocean opened around 140 million years ago as Africa
separated from South America, and about the same time, India separated from Antarctica and Australia, forming the central Indian Ocean. The final major phase of
breakup occurred in the early Cenozoic, as Laurentia separated from Eurasia. As the two plates broke free from each other, the Atlantic Ocean continued to
expand.
</item 3>

<item 4>
Arabian Peninsula
Before the modern era, it was divided into four distinct regions: Hejaz (Tihamah), Najd (Al - Yamama), Southern Arabia (Hadhramaut) and Eastern Arabia. Hejaz
and Najd make up most of Saudi Arabia. Southern Arabia consists of Yemen and some parts of Saudi Arabia (Najran, Jizan, Asir) and Oman (Dhofar). Eastern Arabia
consists of the entire coastal strip of the Persian Gulf.
</item 4>

<item 5>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 5>

<item 6>
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 6>

<item 7>
Israel
Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎
Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The
country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea.
</item 7>

<item 8>
Israel
Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل
‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon
to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and
Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel
Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally.
</item 8>

<item 9>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 9>

<item 10>
Eritrea
Eritrea (/ ˌɛrɪˈtreɪ. ə / or / ˌɛrɪˈtriːə /; Tigrinya: ኤርትራ, listen (help info)), officially the State of Eritrea, is a country in the Horn of Africa, with its
capital at Asmara. It is bordered by Sudan in the west, Ethiopia in the south, and Djibouti in the southeast. The northeastern and eastern parts of Eritrea have
an extensive coastline along the Red Sea. The nation has a total area of approximately 117,600 km (45,406 sq mi), and includes the Dahlak Archipelago and
several of the Hanish Islands. Its toponym Eritrea is based on the Greek name for the Red Sea (Ἐρυθρὰ Θάλασσα Erythra Thalassa), which was first adopted for
Italian Eritrea in 1890.
</item 10>
=== END ITEM id=2948dbbfb202400b ===
