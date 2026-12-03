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

This file has 8 items.

=== ITEM id=f3dc1a7e24671a97 ===
Gold sentences and facts:
Sentence 0: The Park lies within Świętokrzyskie Voivodeship, in Kielce County (Gmina Bieliny, Gmina Daleszyce, Gmina Górno, Gmina Łagów, Gmina Pierzchnica, Gmina Raków).
  Fact 0.0: The Park lies within Świętokrzyskie Voivodeship.
  Fact 0.1: The Park lies in Kielce County.
  Fact 0.2: The Park lies in Gmina Bieliny, Gmina Daleszyce, Gmina Górno, Gmina Łagów, Gmina Pierzchnica and Gmina Raków.
Sentence 1: Bieliny is a village in Kielce County, Świętokrzyskie Voivodeship, in south-central Poland. It is the seat of the gmina (administrative district) called Gmina Bieliny. It lies approximately east of the regional capital Kielce.
  Fact 1.0: Bieliny is a village in Kielce County.
  Fact 1.1: Bieliny is in Świętokrzyskie Voivodeship.
  Fact 1.2: Bieliny is in south-central Poland.
  Fact 1.3: Bieliny is the seat of the gmina (administrative district) called Gmina Bieliny.
  Fact 1.4: Bieliny lies approximately east of the regional capital Kielce.

Retrieved items:
<item 1>
Biłgoraj County
Biłgoraj County () is a unit of territorial administration and local government (powiat) in Lublin Voivodeship, eastern Poland. It was established on January 1,
1999, as a result of the Polish local government reforms passed in 1998. Its administrative seat and largest town is Biłgoraj, which lies south of the regional
capital Lublin. The county contains three other towns: Tarnogród, lying south of Biłgoraj, Józefów, lying east of Biłgoraj, and Frampol, north of Biłgoraj.
</item 1>

<item 2>
Bülach District
Bülach District ("Bezirk Bülach") is one of 12 districts of the Canton of Zürich in Switzerland, with some 117,000 inhabitants the third largest in the canton.
Its administrative capital is Bülach, the largest municipality is Kloten, the location of Zurich Airport. It includes the Rafzerfeld north of the Rhine, with
Rafz, Wil, Hüntwangen and Wasterkingen.
</item 2>

<item 3>
Wilczyce, Świętokrzyskie Voivodeship
Wilczyce is a village in Sandomierz County, Świętokrzyskie Voivodeship, in south-central Poland. It is the seat of the gmina (administrative district) called
Gmina Wilczyce. It lies approximately north-west of Sandomierz and east of the regional capital Kielce.
</item 3>

<item 4>
Bondary
Bondary is a village in the administrative district of Gmina Michałowo, within Białystok County, Podlaskie Voivodeship, in north-eastern Poland, close to the
border with Belarus. It lies approximately south-east of Michałowo and south-east of the regional capital Białystok.
</item 4>

<item 5>
Bieliny, Świętokrzyskie Voivodeship
Bieliny is a village in Kielce County, Świętokrzyskie Voivodeship, in south-central Poland. It is the seat of the gmina (administrative district) called Gmina
Bieliny. It lies approximately east of the regional capital Kielce.
</item 5>

<item 6>
Beszyce
Beszyce is a village in the administrative district of Gmina Koprzywnica, within Sandomierz County, Świętokrzyskie Voivodeship, in south-central Poland. It lies
approximately west of Koprzywnica, south-west of Sandomierz, and south-east of the regional capital Kielce.
</item 6>

<item 7>
Bibice
Bibice is a village in the administrative district of Gmina Zielonki, within Kraków County, Lesser Poland Voivodeship, in southern Poland. It lies approximately
north of the regional capital Kraków.
</item 7>

<item 8>
Gmina Bystra-Sidzina
Gmina Bystra-Sidzina is a rural gmina (administrative district) in Sucha County, Lesser Poland Voivodeship, in southern Poland. Its seat is the village of
Bystra; it also contains the village of Sidzina.
</item 8>

<item 9>
Gmina Brzeziny, Łódź Voivodeship
Gmina Brzeziny is a rural gmina (administrative district) in Brzeziny County, Łódź Voivodeship, in central Poland. Its seat is the town of Brzeziny, although
the town is not part of the territory of the gmina.
</item 9>

<item 10>
Gmina Bełchatów
Gmina Bełchatów is a rural gmina (administrative district) in Bełchatów County, Łódź Voivodeship, in central Poland. Its seat is the town of Bełchatów, although
the town is not part of the territory of the gmina.
</item 10>
=== END ITEM id=f3dc1a7e24671a97 ===

=== ITEM id=afaddfe3d015a645 ===
Gold sentences and facts:
Sentence 0: The modern Conservative Party was created out of the 'Pittite' Tories of the early 19th century. In the late 1820s disputes over political reform broke up this grouping. A government led by the Duke of Wellington collapsed amidst dire election results. Following this disaster Robert Peel set about assembling a new coalition of forces. Peel issued the Tamworth Manifesto in 1834 which set out the basic principles of Conservatism; – the necessity in specific cases of reform in order to survive, but an opposition to unnecessary change, that could lead to "a perpetual vortex of agitation". Meanwhile, the Whigs, along with free trade Tory followers of Robert Peel, and independent Radicals, formed the Liberal Party under Lord Palmerston in 1859, and transformed into a party of the growing urban middle-class, under the long leadership of William Ewart Gladstone.
  Fact 0.0: The modern Conservative Party was created out of the 'Pittite' Tories of the early 19th century.
  Fact 0.1: In the late 1820s, disputes over political reform broke up the Pittite grouping.
  Fact 0.2: A government led by the Duke of Wellington collapsed amidst dire election results.
  Fact 0.3: Following this disaster, Robert Peel set about assembling a new coalition of forces.
  Fact 0.4: Peel issued the Tamworth Manifesto in 1834.
  Fact 0.5: The Tamworth Manifesto set out the basic principles of Conservatism.
  Fact 0.6: The basic principles of Conservatism include the necessity of reform in specific cases in order to survive.
  Fact 0.7: The basic principles of Conservatism include an opposition to unnecessary change.
  Fact 0.8: The Tamworth Manifesto warned that unnecessary change could lead to 'a perpetual vortex of agitation'.
  Fact 0.9: The Whigs, free trade Tory followers of Robert Peel, and independent Radicals formed the Liberal Party under Lord Palmerston in 1859.
  Fact 0.10: The Liberal Party transformed into a party of the growing urban middle-class under the long leadership of William Ewart Gladstone.
Sentence 1: Peel was the second son of Arthur Peel, 1st Viscount Peel, Speaker of the House of Commons and the youngest son of Prime Minister Sir Robert Peel, Bt. His mother was Adelaide, daughter of William Stratford Dugdale. Peel sat as Member of Parliament for Uxbridge bretween 1918 and 1922. He was also a Colonel in the British Army. In 1936 he was created a Baronet, of Eyeworth in the County of Bedford.
  Fact 1.0: Peel was the second son of Arthur Peel, 1st Viscount Peel.
  Fact 1.1: Arthur Peel was Speaker of the House of Commons.
  Fact 1.2: Arthur Peel was the youngest son of Prime Minister Sir Robert Peel, Bt.
  Fact 1.3: Peel's mother was Adelaide, daughter of William Stratford Dugdale.
  Fact 1.4: Peel sat as Member of Parliament for Uxbridge between 1918 and 1922.
  Fact 1.5: Peel was also a Colonel in the British Army.
  Fact 1.6: In 1936 Peel was created a Baronet, of Eyeworth in the County of Bedford.

Retrieved items:
<item 1>
William Yates Peel
Peel was the second son of Sir Robert Peel, 1st Baronet, and his first wife Ellen (née Yates). He was the younger brother of Prime Minister Sir Robert Peel, 2nd
Baronet, and the elder brother of Jonathan Peel. He was educated at Harrow and St John's College, Cambridge. Peel sat as Member of Parliament for Bossiney from
1817 to 1818, for Tamworth from 1818 to 1830, 1835 to 1837 and in 1847, for Yarmouth from 1830 to 1831 and for Cambridge University from 1831 to 1832 and served
under the Duke of Wellington as Under-Secretary of State for the Home Department from 1828 to 1830 and as a Lord of the Treasury under Wellington in 1830 and
again under his brother Sir Robert Peel from 1834 to 1835. In 1834 he was admitted to the Privy Council.
</item 1>

<item 2>
John Darling and Son
John Darling and Son was an Australian wheat merchant and flour milling company founded in Adelaide, South Australia, for many years the largest in Australia.
It was founded by John Darling Sr. (1831–1905), a businessman of Scottish origin, and Member of Parliament for 25 years. He was succeeded by his eldest son,
John Darling, Jr. (1852–1914), also a Member of Parliament, then by Harold Gordon Darling. It was registered as a private company in Victoria in 1953 with three
directors: Norman Darling, Leonard Darling, and Leonard Gordon Darling.
</item 2>

<item 3>
Political party
The modern Conservative Party was created out of the 'Pittite' Tories of the early 19th century. In the late 1820s disputes over political reform broke up this
grouping. A government led by the Duke of Wellington collapsed amidst dire election results. Following this disaster Robert Peel set about assembling a new
coalition of forces. Peel issued the Tamworth Manifesto in 1834 which set out the basic principles of Conservatism; – the necessity in specific cases of reform
in order to survive, but an opposition to unnecessary change, that could lead to "a perpetual vortex of agitation". Meanwhile, the Whigs, along with free trade
Tory followers of Robert Peel, and independent Radicals, formed the Liberal Party under Lord Palmerston in 1859, and transformed into a party of the growing
urban middle-class, under the long leadership of William Ewart Gladstone.
</item 3>

<item 4>
Tony Blair
Anthony Charles Lynton Blair (born 6 May 1953) is a British politician who served as Prime Minister of the United Kingdom from 1997 to 2007 and Leader of the
Labour Party from 1994 to 2007. He is the most recent British Labour Party leader to have won a general election.
</item 4>

<item 5>
Testament of Youth
Testament of Youth is the first instalment, covering 1900–1925, in the memoir of Vera Brittain (1893–1970). It was published in 1933. Brittain's memoir
continues with "Testament of Experience", published in 1957, and encompassing the years 1925–1950. Between these two books comes "Testament of Friendship"
(published in 1940), which is essentially a memoir of Brittain's close colleague and friend Winifred Holtby. A final segment of memoir, to be called "Testament
of Faith" or "Testament of Time", was planned by Brittain but remained unfinished at her death.
</item 5>

<item 6>
Sidney Peel
Peel was the second son of Arthur Peel, 1st Viscount Peel, Speaker of the House of Commons and the youngest son of Prime Minister Sir Robert Peel, Bt. His
mother was Adelaide, daughter of William Stratford Dugdale. Peel sat as Member of Parliament for Uxbridge bretween 1918 and 1922. He was also a Colonel in the
British Army. In 1936 he was created a Baronet, of Eyeworth in the County of Bedford.
</item 6>

<item 7>
Richard Rawle
Richard Rawle was born in 1812 and educated at Trinity College, Cambridge. After graduation, he was ordained in 1839 and accepted the rectory of Cheadle,
Staffordshire. From 1847 to 1864 he was Principal of Codrington College Barbados and then (until his elevation to the Episcopate) Vicar of Tamworth. He died on
10 May 1889.
</item 7>

<item 8>
William Boleyn
Sir William Boleyn (1451 – 10 October 1505) was the son of Sir Geoffrey Boleyn, a wealthy mercer and Lord Mayor of London, and his wife, Anne Hoo. He was the
father of Thomas Boleyn, 1st Earl of Wiltshire, and the paternal grandfather of King Henry VIII's second Queen, Anne Boleyn.
</item 8>

<item 9>
Philip Child
Born in Hamilton, Ontario, the son of William Addison Child and Elizabeth Helen (Harvey) Child graduated from Ridley College, St. Catharines in 1915 and then
studied at Trinity College where he received a Bachelor of Arts degree after serving during World War I. He received a Bachelor of Arts degree from Christ's
College, Cambridge in 1921 and received a Master of Arts and Ph.D. from Harvard University. He was a journalist and taught for a time at the University of
British Columbia while writing several novels. In 1942, he became a professor at Trinity College eventually becoming Chancellor's Professor of English.
</item 9>

<item 10>
Thomas Roe
In 1614, Roe was elected Member of Parliament for Tamworth. From 1615 to 1618, he was ambassador to the court at Agra, India, of the Great Mughal Ruler,
Jahangir. The principal object of the mission was to obtain protection for the East India Company `s factory at Surat. At the Mughal court, Roe allegedly became
a favorite of Jahangir and may have been his drinking partner. This greatly enhanced Roe's status with the Mughals. His journal was a valuable source of
information for the reign of Jahangir.
</item 10>
=== END ITEM id=afaddfe3d015a645 ===

=== ITEM id=5fa2b1ee38daad4a ===
Gold sentences and facts:
Sentence 0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 0.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 0.1: Saudi Arabia is the largest country of Arabia.
  Fact 0.2: Saudi Arabia borders the Persian Gulf and the Red Sea, north of Yemen.
  Fact 0.3: Saudi Arabia's extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 0.4: The Kingdom of Saudi Arabia occupies 80% of the Arabian Peninsula.
  Fact 0.5: Most of Saudi Arabia's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 0.6: Because the boundaries are undefined, the exact size of Saudi Arabia remains unknown.
  Fact 0.7: The Republic of Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 0.8: The Saudi government estimates the kingdom's area at 2,217,949 square kilometres.
  Fact 0.9: Other reputable estimates of the kingdom's area vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 0.10: Less than 1% of the total area of Saudi Arabia is suitable for cultivation.
  Fact 0.11: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
Sentence 1: For much of the region's history a patchwork of tribal rulers controlled most of the area. The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia. From the mid-18th century, imbued with the religious zeal of the Wahhabi Islamic movement, they became aggressively expansionist. Over the following 150 years, the extent of the Al Saud territory fluctuated. However, between 1902 and 1927, the Al Saud leader, Abdulaziz, carried out a series of wars of conquest which resulted in his establishing the Kingdom of Saudi Arabia in 1930.
  Fact 1.0: For much of the region's history, a patchwork of tribal rulers controlled most of the area.
  Fact 1.1: The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia.
  Fact 1.2: From the mid-18th century, the Al Saud, imbued with the religious zeal of the Wahhabi Islamic movement, became aggressively expansionist.
  Fact 1.3: Over the following 150 years, the extent of the Al Saud territory fluctuated.
  Fact 1.4: Between 1902 and 1927, the Al Saud leader Abdulaziz carried out a series of wars of conquest.
  Fact 1.5: Abdulaziz's wars of conquest resulted in his establishing the Kingdom of Saudi Arabia in 1930.
Sentence 2: A shamal (, 'north') is a northwesterly wind blowing over Iraq and the Persian Gulf states (including Saudi Arabia and Kuwait), often strong during the day, but decreasing at night. This weather effect occurs anywhere from once to several times a year, mostly in summer but sometimes in winter. The resulting wind typically creates large sandstorms that impact Iraq, most sand having been picked up from Jordan and Syria.
  Fact 2.0: A shamal is a northwesterly wind blowing over Iraq and the Persian Gulf states, including Saudi Arabia and Kuwait.
  Fact 2.1: A shamal is often strong during the day but decreasing at night.
  Fact 2.2: A shamal occurs anywhere from once to several times a year.
  Fact 2.3: A shamal mostly occurs in summer but sometimes in winter.
  Fact 2.4: A shamal typically creates large sandstorms that impact Iraq.
  Fact 2.5: Most sand in these sandstorms has been picked up from Jordan and Syria.
Sentence 3: Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل ‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally. The population of Israel was estimated in 2017 to be 8,777,580 people, of whom 74.7% were Jewish, 20.8% Arab and 4.5% others.
  Fact 3.0: Israel is a country in the Middle East.
  Fact 3.1: Israel is on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea.
  Fact 3.2: Israel has land borders with Lebanon to the north and Syria to the northeast.
  Fact 3.3: Israel has a land border with Jordan on the east.
  Fact 3.4: Israel has land borders with the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively.
  Fact 3.5: Israel has a land border with Egypt to the southwest.
  Fact 3.6: Israel contains geographically diverse features within its relatively small area.
  Fact 3.7: Israel's economy and technology center is Tel Aviv.
  Fact 3.8: Israel's seat of government and proclaimed capital is Jerusalem.
  Fact 3.9: The state of Israel's sovereignty over East Jerusalem is not recognised internationally.
  Fact 3.10: The population of Israel was estimated in 2017 to be 8,777,580 people.
  Fact 3.11: Of Israel's population, 74.7% were Jewish, 20.8% Arab and 4.5% others.
  Fact 3.12: Israel is officially the State of Israel.

Retrieved items:
<item 1>
Israel
Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎
Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The
country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea.
</item 1>

<item 2>
Israel
It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of
Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It
contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the
self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally
unrecognized.[note 1]
</item 2>

<item 3>
Israel
On 11 March 1978, a PLO guerilla raid from Lebanon led to the Coastal Road Massacre. Israel responded by launching an invasion of southern Lebanon to destroy
the PLO bases south of the Litani River. Most PLO fighters withdrew, but Israel was able to secure southern Lebanon until a UN force and the Lebanese army could
take over. The PLO soon resumed its policy of attacks against Israel. In the next few years, the PLO infiltrated the south and kept up a sporadic shelling
across the border. Israel carried out numerous retaliatory attacks by air and on the ground.
</item 3>

<item 4>
Israel
Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل
‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon
to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and
Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel
Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally.
</item 4>

<item 5>
Shield of Solomon
Shield of Solomon is a documentary by Igal Hecht and Chutzpa Productions about the story of four War in Darfur refugees who have found sanctuary in the Jewish
state of Israel.
</item 5>

<item 6>
Israel
After World War II, Britain found itself in intense conflict with the Jewish community over Jewish immigration limits, as well as continued conflict with the
Arab community over limit levels. The Haganah joined Irgun and Lehi in an armed struggle against British rule. At the same time, hundreds of thousands of Jewish
Holocaust survivors and refugees sought a new life far from their destroyed communities in Europe. The Yishuv attempted to bring these refugees to Palestine but
many were turned away or rounded up and placed in detention camps in Atlit and Cyprus by the British. Escalating violence culminated with the 1946 King David
Hotel bombing which Bruce Hoffman characterized as one of the "most lethal terrorist incidents of the twentieth century". In 1947, the British government
announced it would withdraw from Mandatory Palestine, stating it was unable to arrive at a solution acceptable to both Arabs and Jews.
</item 6>

<item 7>
Ami'oz
Ami'oz () is a moshav in southern Israel. Located in the Hevel Eshkol area of the north-western Negev desert near the border with the Gaza Strip, it falls under
the jurisdiction of Eshkol Regional Council. In it had a population of .
</item 7>

<item 8>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 8>

<item 9>
Shamal (wind)
A shamal (, 'north') is a northwesterly wind blowing over Iraq and the Persian Gulf states (including Saudi Arabia and Kuwait), often strong during the day, but
decreasing at night. This weather effect occurs anywhere from once to several times a year, mostly in summer but sometimes in winter. The resulting wind
typically creates large sandstorms that impact Iraq, most sand having been picked up from Jordan and Syria.
</item 9>

<item 10>
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 10>
=== END ITEM id=5fa2b1ee38daad4a ===

=== ITEM id=8a2928319bdefb8a ===
Gold sentences and facts:
Sentence 0: Helen Pitts Douglass (1838–1903) was an American suffragist and abolitionist, known for being the second wife of Frederick Douglass. She also created the Frederick Douglass Memorial and Historical Association.
  Fact 0.0: Helen Pitts Douglass lived from 1838 to 1903.
  Fact 0.1: Helen Pitts Douglass was an American suffragist.
  Fact 0.2: Helen Pitts Douglass was an abolitionist.
  Fact 0.3: Helen Pitts Douglass was the second wife of Frederick Douglass.
  Fact 0.4: Helen Pitts Douglass created the Frederick Douglass Memorial and Historical Association.
Sentence 1: The North Star was a nineteenth - century anti-slavery newspaper published from the Talman Building in Rochester, New York by abolitionist Frederick Douglass. The paper commenced publication on December 3, 1847 and ceased as The North Star in June 1851 when it merged with Gerrit Smith's Liberty Party Paper (based in Syracuse, New York) to form Frederick Douglass' Paper. The North Star's slogan was ``Right is of no Sex -- Truth is of no Color -- God is the Father of us all, and we are all Brethren. ''
  Fact 1.0: The North Star was a nineteenth-century anti-slavery newspaper.
  Fact 1.1: The North Star was published from the Talman Building in Rochester, New York.
  Fact 1.2: The North Star was published by abolitionist Frederick Douglass.
  Fact 1.3: The North Star commenced publication on December 3, 1847.
  Fact 1.4: The North Star ceased as The North Star in June 1851.
  Fact 1.5: The North Star merged with Gerrit Smith's Liberty Party Paper in June 1851 when it ceased.
  Fact 1.6: Gerrit Smith's Liberty Party Paper was based in Syracuse, New York.
  Fact 1.7: The merger formed Frederick Douglass' Paper.
  Fact 1.8: The North Star's slogan was ``Right is of no Sex -- Truth is of no Color -- God is the Father of us all, and we are all Brethren. ''

Retrieved items:
<item 1>
Eliza Lee
Eliza (Buckminster) Lee (1792–1864) was an American author, the daughter of Joseph Buckminster. She was born in Portsmouth, New Hampshire; was well educated by
her father and brother, Joseph Stevens Buckminster; married a Thomas Lee of Boston; became a writer; and was unusually felicitous in her descriptions of New
England life. She wrote, notably: "Sketches of New England Life" (1837); "Naomi, or Boston Two Hundred Years Ago" (1848); and memoirs of her father and brother
(1849). She translated from the German, wrote a life of Jean Paul (1842), and published an historical novel, "Parthenia, the Last Days of Paganism" (1858).
</item 1>

<item 2>
Anna Claypoole Peale
Anna Claypoole Peale was born on March 6, 1791, in Philadelphia, Pennsylvania, to James Peale (1749–1831) and Mary Chambers Claypoole Peale (1753–1829). Anna
was the fourth of six children, and the third daughter. Her siblings were: Jane Ramsay (1785–1834), Maria (1787–1866), James Jr. (1789–1876), Margaretta
Angelica (1795–1882), Sarah Miriam (Sally) (1800–1885) and Eleanor. Anna was the only child to carry the Claypoole name, and used it throughout her career.
</item 2>

<item 3>
William Cooper Nell
William Cooper Nell (December 16, 1816 – May 25, 1874) was an African-American abolitionist, journalist, publisher, author, and civil servant of Boston,
Massachusetts, who worked for integration of schools and public facilities in the state. Writing for abolitionist newspapers "The Liberator" and "The North
Star", he helped publicize the anti-slavery cause. He published the "North Star" from 1847 to 18xx, moving temporarily to Rochester, New York.
</item 3>

<item 4>
The North Star (anti-slavery newspaper)
The North Star was a nineteenth - century anti-slavery newspaper published from the Talman Building in Rochester, New York by abolitionist Frederick Douglass.
The paper commenced publication on December 3, 1847 and ceased as The North Star in June 1851 when it merged with Gerrit Smith's Liberty Party Paper (based in
Syracuse, New York) to form Frederick Douglass' Paper. The North Star's slogan was ``Right is of no Sex -- Truth is of no Color -- God is the Father of us all,
and we are all Brethren. ''
</item 4>

<item 5>
Mary Birdsall
Mary B. Thistlethwaite Birdsall (1828–1894) was born in Pennsylvania to English immigrants. She grew up on a farm near Richmond, Indiana, where she married
Thomas Birdsall in 1848. They had three sons together. She was a journalist, a suffragist, and a temperance worker. She began her journalism career as the
woman's editor at the "Indiana Farmer" newspaper. For about five years she owned "The Lily", a newspaper for women, which she purchased from suffragist Amelia
Bloomer in 1854. She helped organize the second women's rights convention in Indiana. At that Indiana Convention in 1852, she was elected to be secretary for
the newly formed Indiana Woman's Suffrage Association (IWSA), eventually becoming president of the organization. Birdsall was a vice-president at the fourth
National Women's Rights Convention in Cleveland, Ohio, in 1853. She was among the first three women to address the Indiana legislature to present the 1859
Women's Rights Petition, speaking for a half-hour in support of women's suffrage.
</item 5>

<item 6>
Helen Pitts Douglass
Helen Pitts Douglass (1838–1903) was an American suffragist and abolitionist, known for being the second wife of Frederick Douglass. She also created the
Frederick Douglass Memorial and Historical Association.
</item 6>

<item 7>
Charles Chauncey Burr
Charles Chauncey Burr (1817–1883) was an American journalist, author, and publisher. A native of Maine, he became an intimate friend of Edgar Allan Poe and his
family, and published a number of magazines and newspapers.
</item 7>

<item 8>
Thomas S. Hinde
Thomas Spottswood Hinde (April 19, 1785 – February 9, 1846) was an American newspaper editor, opponent of slavery, author, historian, real estate investor,
Methodist minister and a founder of the city of Mount Carmel, Illinois. Members of the Hinde family were prominent in Virginia, Kentucky, Ohio, and Illinois.
His sons Charles T. Hinde became a shipping magnate and Edmund C. Hinde an adventurer. He was the father-in-law of judge Charles H. Constable.
</item 8>

<item 9>
Ellen Hamlin
Ellen Vesta Emery Hamlin (September 14, 1835 – February 1, 1925) was the second wife of Vice President Hannibal Hamlin who served in the first term of the
administration of President Abraham Lincoln. They were married a year after the death of his first wife Sarah Jane Emery in 1855 who was also her half-sister.
She had two children with Hannibal Hamlin: Hannibal Emery, who later became the attorney general of Maine, and Frank. Hamlin also had four children from his
first marriage: George Hamlin, Charles Hamlin, Cyrus Hamlin, and Sarah Hamlin Batchelder.
</item 9>

<item 10>
Susan Paul
Susan Paul (1809–1841) was an African-American abolitionist from Boston, Massachusetts. A primary school teacher and member of the Boston Female Anti-Slavery
Society, Paul also wrote the first biography of an African American published in the United States. The book, "Memoir of James Jackson", was published in 1835.
</item 10>
=== END ITEM id=8a2928319bdefb8a ===

=== ITEM id=e31281c87f700cd7 ===
Gold sentences and facts:
Sentence 0: By 1900, 7,531 people lived in the city. The population increased gradually to 13,913 in 1910. At about this time, the U.S. Veterans Administration had begun construction on the present Veterans Hospital. Many veterans who had been gassed in World War I and were in need of respiratory therapy began coming to Tucson after the war, due to the clean dry air. Over the following years the city continued to grow, with the population increasing to 20,292 in 1920 and 36,818 in 1940. In 2006 the population of Pima County, in which Tucson is located, passed one million while the City of Tucson's population was 535,000.
  Fact 0.0: By 1900, 7,531 people lived in the city.
  Fact 0.1: The city's population increased gradually to 13,913 in 1910.
  Fact 0.2: Around 1910, the U.S. Veterans Administration had begun construction on the present Veterans Hospital.
  Fact 0.3: Many veterans who had been gassed in World War I and were in need of respiratory therapy began coming to Tucson after the war.
  Fact 0.4: Veterans came to Tucson after the war due to its clean dry air.
  Fact 0.5: The city continued to grow, with its population increasing to 20,292 in 1920.
  Fact 0.6: The city's population increased to 36,818 in 1940.
  Fact 0.7: In 2006 the population of Pima County, in which Tucson is located, passed one million.
  Fact 0.8: In 2006 the City of Tucson's population was 535,000.
Sentence 1: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation offerings within Pima County including Tucson, AZ.
  Fact 1.0: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona.
  Fact 1.1: Pima County Natural Resources, Parks and Recreation manages the natural resources within Pima County.
  Fact 1.2: Pima County Natural Resources, Parks and Recreation manages the parks and recreation offerings within Pima County.
  Fact 1.3: The Pima County parks and recreation offerings include those in Tucson, AZ.
Sentence 2: Eric Marcus Municipal Airport is a county-owned, public-use airport in Pima County, Arizona, United States. It is located north of the central business district of Ajo and is about southwest of Phoenix. The airport was renamed on February 11, 2006; it was formerly known as Ajo Municipal Airport.
  Fact 2.0: Eric Marcus Municipal Airport is a county-owned, public-use airport in Pima County, Arizona, United States.
  Fact 2.1: Eric Marcus Municipal Airport is located north of the central business district of Ajo.
  Fact 2.2: Eric Marcus Municipal Airport is located southwest of Phoenix (the distance is not stated).
  Fact 2.3: The airport was renamed on February 11, 2006.
  Fact 2.4: The airport was formerly known as Ajo Municipal Airport.

Retrieved items:
<item 1>
Richmond, Virginia
As of the census of 2000, there were 197,790 people, 84,549 households, and 43,627 families residing in the city. The population density was 3,292.6 people per
square mile (1,271.3/km²). There were 92,282 housing units at an average density of 1,536.2 per square mile (593.1/km²). The racial makeup of the city was 38.3%
White, 57.2% African American, 0.2% Native American, 1.3% Asian, 0.1% Pacific Islander, 1.5% from other races, and 1.5% from two or more races. Hispanic or
Latino of any race were 2.6% of the population.
</item 1>

<item 2>
Bergen, North Dakota
Bergen is a city in McHenry County, North Dakota, United States. The population was just 7 at the 2010 Census. It is part of the Minot Micropolitan Statistical
Area. Bergen was founded in 1905 and named after Bergen, Norway.
</item 2>

<item 3>
Altoona, Iowa
As of the census of 2000, there were 10,345 people, 3,850 households, and 2,895 families residing in the city. The population density was 1,835.4 people per
square mile (708.2/km²). There were 3,959 housing units at an average density of 557.3 per square mile (215.3/km²). The racial makeup of the city was 97.11%
White, 0.92% African American, 0.33% Native American, 0.46% Asian, 0.41% Pacific Islander, 0.77% from other races, and 1.20% from two or more races. Hispanic or
Latino of any race were 1.65% of the population.
</item 3>

<item 4>
Browns Valley, Minnesota
As of the census of 2000, there were 690 people, 285 households, and 171 families residing in the city.  The population density was 878.5 people per square mile
(337.2/km²).  There were 317 housing units at an average density of 403.6 per square mile (154.9/km²).  The racial makeup of the city was 82.61% White, 15.80%
Native American, 0.43% Asian, 0.14% Pacific Islander, 0.14% from other races, and 0.87% from two or more races. Hispanic or Latino of any race were 1.74% of the
population.
</item 4>

<item 5>
Panora, Iowa
As of the census of 2010, there were 1,124 people, 460 households, and 286 families residing in the city. The population density was 624.4 inhabitants per
square mile (241.1/km2). There were 522 housing units at an average density of 290.0 per square mile (112.0/km2). The racial makeup of the city was 98.5% White,
0.2% African American, 0.4% Asian, 0.1% from other races, and 0.9% from two or more races. Hispanic or Latino of any race were 1.4% of the population.
</item 5>

<item 6>
Tucson, Arizona
By 1900, 7,531 people lived in the city. The population increased gradually to 13,913 in 1910. At about this time, the U.S. Veterans Administration had begun
construction on the present Veterans Hospital. Many veterans who had been gassed in World War I and were in need of respiratory therapy began coming to Tucson
after the war, due to the clean dry air. Over the following years the city continued to grow, with the population increasing to 20,292 in 1920 and 36,818 in
1940. In 2006 the population of Pima County, in which Tucson is located, passed one million while the City of Tucson's population was 535,000.
</item 6>

<item 7>
Munich
From only 24,000 inhabitants in 1700, the city population doubled about every 30 years. It was 100,000 in 1852, 250,000 in 1883 and 500,000 in 1901. Since then,
Munich has become Germany's third largest city. In 1933, 840,901 inhabitants were counted, and in 1957 over 1 million.
</item 7>

<item 8>
New York City
In 2014, the city had an estimated population density of 27,858 people per square mile (10,756/km²), rendering it the most densely populated of all
municipalities housing over 100,000 residents in the United States; however, several small cities (of fewer than 100,000) in adjacent Hudson County, New Jersey
are more dense overall, as per the 2000 Census. Geographically co-extensive with New York County, the borough of Manhattan's population density of 71,672 people
per square mile (27,673/km²) makes it the highest of any county in the United States and higher than the density of any individual American city.
</item 8>

<item 9>
Eric Marcus Municipal Airport
Eric Marcus Municipal Airport is a county-owned, public-use airport in Pima County, Arizona, United States. It is located north of the central business district
of Ajo and is about southwest of Phoenix. The airport was renamed on February 11, 2006; it was formerly known as Ajo Municipal Airport.
</item 9>

<item 10>
Harrisburg, South Dakota
As of the census of 2010, there were 4,089 people, 1,423 households, and 1,133 families residing in the city. The population density was 1,648.8 inhabitants per
square mile (636.6/km2). There were 1,507 housing units at an average density of 607.7 per square mile (234.6/km2). The racial makeup of the city was 96.8%
White, 0.5% African American, 0.2% Native American, 0.3% Asian, 0.2% from other races, and 2.0% from two or more races. Hispanic or Latino of any race were 1.3%
of the population.
</item 10>

<item 11>
Onamia, Minnesota
As of the census of 2010, there were 878 people, 349 households, and 167 families residing in the city. The population density was 914.6 inhabitants per square
mile (353.1/km2). There were 398 housing units at an average density of 414.6 per square mile (160.1/km2). The racial makeup of the city was 83.0% White, 2.3%
African American, 9.9% Native American, 0.7% Asian, 0.3% from other races, and 3.8% from two or more races. Hispanic or Latino of any race were 1.7% of the
population.
</item 11>

<item 12>
San Diego
The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego
extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the
Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California
larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
</item 12>

<item 13>
Dow City, Iowa
As of the census of 2010, there were 510 people, 219 households, and 137 families residing in the city. The population density was 1,593.8 inhabitants per
square mile (615.4/km2). There were 242 housing units at an average density of 756.3 per square mile (292.0/km2). The racial makeup of the city was 93.1% White,
0.2% Native American, 6.1% from other races, and 0.6% from two or more races. Hispanic or Latino of any race were 9.0% of the population.
</item 13>

<item 14>
Fresno, California
The population of Fresno grew from a 1960 census population of 134,000 to a 2000 census population of 428,000. With a census - estimated 2017 population of
527,438, Fresno is the fifth-most populous city in California, the most populous city in the Central Valley, the most populous inland city in California, and
the 34th-most populous city in the nation.
</item 14>

<item 15>
Geneva, Nebraska
As of the census of 2000, there were 2,226 people, 957 households, and 618 families residing in the city. The population density was 1,486.5 people per square
mile (573.0/km²). There were 1,050 housing units at an average density of 701.2 per square mile (270.3/km²). The racial makeup of the city was 99.01% White,
0.04% African American, 0.27% Native American, 0.45% from other races, and 0.22% from two or more races. Hispanic or Latino of any race were 0.81% of the
population.
</item 15>

<item 16>
Friend, Nebraska
As of the census of 2000, there were 1,174 people, 475 households, and 326 families residing in the city. The population density was 1,473.4 people per square
mile (566.6/km²). There were 516 housing units at an average density of 647.6 per square mile (249.0/km²). The racial makeup of the city was 98.64% White, 0.26%
Native American, 0.34% from other races, and 0.77% from two or more races. Hispanic or Latino of any race were 0.85% of the population.
</item 16>

<item 17>
Elk Point, South Dakota
As of the census of 2010, there were 1,963 people, 770 households, and 505 families residing in the city. The population density was 1,443.4 inhabitants per
square mile (557.3/km2). There were 830 housing units at an average density of 610.3 per square mile (235.6/km2). The racial makeup of the city was 97.0% White,
0.3% African American, 0.6% Native American, 0.2% Asian, 0.8% from other races, and 1.2% from two or more races. Hispanic or Latino of any race were 1.5% of the
population.
</item 17>

<item 18>
Atlantic City, New Jersey
At the 2010 United States Census, there were 39,558 people, 15,504 households, and 8,558 families residing in the city. The population density was 3,680.8 per
square mile (1,421.2/km2). There were 20,013 housing units at an average density of 1,862.2 per square mile (719.0/km2). The racial makeup of the city was
26.65% (10,543) White, 38.29% (15,148) Black or African American, 0.61% (242) Native American, 15.55% (6,153) Asian, 0.05% (18) Pacific Islander, 14.03% (5,549)
from other races, and 4.82% (1,905) from two or more races. Hispanics or Latinos of any race were 30.45% (12,044) of the population.
</item 18>

<item 19>
Fontanelle, Iowa
As of the census of 2010, there were 672 people, 304 households, and 164 families residing in the city. The population density was 700.0 inhabitants per square
mile (270.3/km2). There were 336 housing units at an average density of 350.0 per square mile (135.1/km2). The racial makeup of the city was 99.7% White, 0.1%
from other races, and 0.1% from two or more races. Hispanic or Latino of any race were 0.6% of the population.
</item 19>

<item 20>
Minneapolis, Kansas
Minneapolis is a city in and the county seat of Ottawa County, Kansas, United States. As of the 2010 census, the city population was 2,032.
</item 20>
=== END ITEM id=e31281c87f700cd7 ===

=== ITEM id=29b80ffe7c4bb573 ===
Gold sentences and facts:
Sentence 0: Horst Teltschik, Kohl's foreign policy advisor, later recalled that Germany would have paid ``100 billion deutschmarks ''if the Soviets demanded it. The USSR did not make such great demands, however, with Gorbachev stating in February 1990 that`` The Germans must decide for themselves what path they choose to follow''. In May 1990 he repeated his remark in the context of NATO membership while meeting Bush, amazing both the Americans and Germans. This removed the last significant roadblock to Germany being free to choose its international alignments, though Kohl made no secret that he intended for the reunified Germany to inherit West Germany's seats in NATO and the EC.
  Fact 0.0: Horst Teltschik was Kohl's foreign policy advisor.
  Fact 0.1: Horst Teltschik later recalled that Germany would have paid 100 billion deutschmarks if the Soviets demanded it.
  Fact 0.2: The USSR did not make such great demands.
  Fact 0.3: Gorbachev stated in February 1990 that The Germans must decide for themselves what path they choose to follow.
  Fact 0.4: In May 1990, Gorbachev repeated his remark in the context of NATO membership while meeting Bush.
  Fact 0.5: Gorbachev's May 1990 remark amazed both the Americans and Germans.
  Fact 0.6: This removed the last significant roadblock to Germany being free to choose its international alignments.
  Fact 0.7: Kohl made no secret that he intended for the reunified Germany to inherit West Germany's seats in NATO and the EC.
Sentence 1: Two controversies during the campaign tested him and his staff, but did not affect the campaign. One involved a report that Nixon had improperly received funds from a secret trust. Nixon spoke out adroitly to avoid potential damage, but the matter permanently alienated the two candidates. The second issue centered on Eisenhower's relented decision to confront the controversial methods of Joseph McCarthy on his home turf in a Wisconsin appearance. Just two weeks prior to the election, Eisenhower vowed to go to Korea and end the war there. He promised to maintain a strong commitment against Communism while avoiding the topic of NATO; finally, he stressed a corruption-free, frugal administration at home.
  Fact 1.0: Two controversies during the campaign tested Eisenhower and his staff.
  Fact 1.1: The two controversies did not affect the campaign.
  Fact 1.2: One controversy involved a report that Nixon had improperly received funds from a secret trust.
  Fact 1.3: Nixon spoke out adroitly to avoid potential damage.
  Fact 1.4: The matter permanently alienated the two candidates.
  Fact 1.5: The second issue centered on Eisenhower's relented decision to confront the controversial methods of Joseph McCarthy on his home turf in a Wisconsin appearance.
  Fact 1.6: Just two weeks prior to the election, Eisenhower vowed to go to Korea and end the war there.
  Fact 1.7: Eisenhower promised to maintain a strong commitment against Communism.
  Fact 1.8: Eisenhower avoided the topic of NATO.
  Fact 1.9: Eisenhower stressed a corruption-free, frugal administration at home.
Sentence 2: Hero of Socialist Labour () was an honorary title in Albania and other Warsaw Pact countries. It was the highest degree of distinction for exceptional achievements in national economy and culture. It provided a similar status to the title People's Hero of Albania that was awarded for heroic deeds, but unlike the latter, was awarded to citizens who contributed to the development of Albania's industry, agriculture, transportation, trade, science and technology and promoted the might and the glory of Albania.
  Fact 2.0: Hero of Socialist Labour was an honorary title in Albania and other Warsaw Pact countries.
  Fact 2.1: Hero of Socialist Labour was the highest degree of distinction for exceptional achievements in national economy and culture.
  Fact 2.2: Hero of Socialist Labour provided a similar status to the title People's Hero of Albania.
  Fact 2.3: The title People's Hero of Albania was awarded for heroic deeds.
  Fact 2.4: Unlike People's Hero of Albania, Hero of Socialist Labour was awarded to citizens who contributed to the development of Albania's industry, agriculture, transportation, trade, science and technology.
  Fact 2.5: Hero of Socialist Labour was awarded to citizens who promoted the might and the glory of Albania.
Sentence 3: The Warsaw Treaty's organization was two-fold: the Political Consultative Committee handled political matters, and the Combined Command of Pact Armed Forces controlled the assigned multi-national forces, with headquarters in Warsaw, Poland. Furthermore, the Supreme Commander of the Unified Armed Forces of the Warsaw Treaty Organization which commands and controls all the military forces of the member countries was also a First Deputy Minister of Defense of the USSR, and the Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of the USSR. Therefore, although ostensibly an international collective security alliance, the USSR dominated the Warsaw Treaty armed forces.
  Fact 3.0: The Warsaw Treaty's organization was two-fold.
  Fact 3.1: The Political Consultative Committee handled political matters of the Warsaw Treaty.
  Fact 3.2: The Combined Command of Pact Armed Forces controlled the assigned multi-national forces.
  Fact 3.3: The Combined Command of Pact Armed Forces had headquarters in Warsaw, Poland.
  Fact 3.4: The Supreme Commander of the Unified Armed Forces of the Warsaw Treaty Organization commands and controls all military forces of the member countries.
  Fact 3.5: The Supreme Commander of the Unified Armed Forces was also a First Deputy Minister of Defense of the USSR.
  Fact 3.6: The Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of the USSR.
  Fact 3.7: Although ostensibly an international collective security alliance, the USSR dominated the Warsaw Treaty armed forces.

Retrieved items:
<item 1>
Southern Europe
The Nazi regime under Adolf Hitler came to power in 1933, and along with Mussolini's Italy sought to gain control of the continent by the Second World War.
Following the Allied victory in the Second World War, Europe was divided by the Iron Curtain. The countries in Southeastern Europe were dominated by the Soviet
Union and became communist states. The major non-communist Southern European countries joined a US-led military alliance (NATO) and formed the European Economic
Community amongst themselves. The countries in the Soviet sphere of influence joined the military alliance known as the Warsaw Pact and the economic bloc called
Comecon. Yugoslavia was neutal.
</item 1>

<item 2>
Molotov–Ribbentrop Pact
By the end of May, drafts were formally presented. In mid-June, the main Tripartite negotiations started. The discussion was focused on potential guarantees to
central and east European countries should a German aggression arise. The USSR proposed to consider that a political turn towards Germany by the Baltic states
would constitute an "indirect aggression" towards the Soviet Union. Britain opposed such proposals, because they feared the Soviets' proposed language could
justify a Soviet intervention in Finland and the Baltic states, or push those countries to seek closer relations with Germany. The discussion about a definition
of "indirect aggression" became one of the sticking points between the parties, and by mid-July, the tripartite political negotiations effectively stalled,
while the parties agreed to start negotiations on a military agreement, which the Soviets insisted must be entered into simultaneously with any political
agreement.
</item 2>

<item 3>
Warsaw Pact
On 25 February 1991, the Warsaw Pact was declared disbanded at a meeting of defense and foreign ministers from remaining Pact countries meeting in Hungary. On 1
July 1991, in Prague, the Czechoslovak President Václav Havel formally ended the 1955 Warsaw Treaty Organization of Friendship, Cooperation, and Mutual
Assistance and so disestablished the Warsaw Treaty after 36 years of military alliance with the USSR. In fact, the treaty was de facto disbanded in December
1989 during the violent revolution in Romania, which toppled the communist government, without military intervention form other member states. The USSR
disestablished itself in December 1991.
</item 3>

<item 4>
Warsaw Pact
The strategy behind the formation of the Warsaw Pact was driven by the desire of the Soviet Union to dominate Central and Eastern Europe. This policy was driven
by ideological and geostrategic reasons. Ideologically, the Soviet Union arrogated the right to define socialism and communism and act as the leader of the
global socialist movement. A corollary to this idea was the necessity of intervention if a country appeared to be violating core socialist ideas and Communist
Party functions, which was explicitly stated in the Brezhnev Doctrine. Geostrategic principles also drove the Soviet Union to prevent invasion of its territory
by Western European powers.
</item 4>

<item 5>
Warsaw Pact
The eight member countries of the Warsaw Pact pledged the mutual defense of any member who would be attacked. Relations among the treaty signatories were based
upon mutual non-intervention in the internal affairs of the member countries, respect for national sovereignty, and political independence. However, almost all
governments of those member states were indirectly controlled by the Soviet Union.
</item 5>

<item 6>
Molotov–Ribbentrop Pact
Soviet propaganda and representatives went to great lengths to minimize the importance of the fact that they had opposed and fought against the Nazis in various
ways for a decade prior to signing the Pact. Upon signing the pact, Molotov tried to reassure the Germans of his good intentions by commenting to journalists
that "fascism is a matter of taste". For its part, Nazi Germany also did a public volte-face regarding its virulent opposition to the Soviet Union, though
Hitler still viewed an attack on the Soviet Union as "inevitable".[citation needed]
</item 6>

<item 7>
Warsaw Pact
The Warsaw Pact (formally, the Treaty of Friendship, Co-operation, and Mutual Assistance, sometimes, informally WarPac, akin in format to NATO) was a collective
defense treaty among Soviet Union and seven Soviet satellite states in Central and Eastern Europe in existence during the Cold War. The Warsaw Pact was the
military complement to the Council for Mutual Economic Assistance (CoMEcon), the regional economic organization for the communist states of Central and Eastern
Europe. The Warsaw Pact was created in reaction to the integration of West Germany into NATO in 1955 per the Paris Pacts of 1954, but it is also considered to
have been motivated by Soviet desires to maintain control over military forces in Central and Eastern Europe.
</item 7>

<item 8>
Warsaw Pact
Before creation of Warsaw Pact, fearing Germany rearmed, Czechoslovak leadership sought to create security pact with East Germany and Poland. These states
protested strongly against re-militarization of West Germany. The Warsaw Pact was primarily put in place as a consequence of the rearming of West Germany inside
NATO. Soviet leaders, as many European countries in both western and eastern side, feared Germany being once again a military power as a direct threat and
German militarism remained a fresh memory among Soviets and Eastern Europeans. As Soviet Union had already bilateral treaties with all of its eastern
satellites, the Pact has been long considered 'superfluous', and because of the rushed way in which it was conceived, NATO officials labeled it as a 'cardboard
castle'. Previously, in March 1954, the USSR, fearing the restoration of German Militarism in West Germany, requested admission to NATO.
</item 8>

<item 9>
Warsaw Pact
The Warsaw Pact, formally known as the Treaty of Friendship, Cooperation and Mutual Assistance, was a collective defence treaty signed in Warsaw, Poland among
the Soviet Union and seven Soviet satellite states of Central and Eastern Europe during the Cold War. The Warsaw Pact was the military complement to the Council
for Mutual Economic Assistance (CoMEcon), the regional economic organization for the socialist states of Central and Eastern Europe. The Warsaw Pact was created
in reaction to the integration of West Germany into NATO in 1955 per the London and Paris Conferences of 1954, but it is also considered to have been motivated
by Soviet desires to maintain control over military forces in Central and Eastern Europe.
</item 9>

<item 10>
German reunification
Horst Teltschik, Kohl's foreign policy advisor, later recalled that Germany would have paid ``100 billion deutschmarks ''if the Soviets demanded it. The USSR
did not make such great demands, however, with Gorbachev stating in February 1990 that`` The Germans must decide for themselves what path they choose to
follow''. In May 1990 he repeated his remark in the context of NATO membership while meeting Bush, amazing both the Americans and Germans. This removed the last
significant roadblock to Germany being free to choose its international alignments, though Kohl made no secret that he intended for the reunified Germany to
inherit West Germany's seats in NATO and the EC.
</item 10>
=== END ITEM id=29b80ffe7c4bb573 ===

=== ITEM id=4e339184ce9e0e2f ===
Gold sentences and facts:
Sentence 0: WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
  Fact 0.0: WIZE (1340 AM), branded WIZE AM 1340, is a commercial radio station in Springfield, Ohio
  Fact 0.1: WIZE is owned by iHeartMedia, Inc. as part of its Dayton cluster
  Fact 0.2: WIZE's main format is classic country targeted toward Springfield
  Fact 0.3: WIZE's transmitter is located in Springfield
  Fact 0.4: WIZE's former studios are located in Springfield
Sentence 1: Jackson Township is one of eleven townships in Randolph County, Indiana, United States. As of the 2010 census, its population was 619 and it contained 250 housing units.
  Fact 1.0: Jackson Township is one of eleven townships in Randolph County, Indiana, United States
  Fact 1.1: As of the 2010 census, Jackson Township's population was 619
  Fact 1.2: Jackson Township contained 250 housing units
Sentence 2: Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's first capital.
  Fact 2.0: The county motto is "Where Illinois Began"
  Fact 2.1: The motto reflects the county's important role in the state's history
  Fact 2.2: The county contains the historically important village of Kaskaskia
  Fact 2.3: Kaskaskia was Illinois's first capital
Sentence 3: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate. Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
  Fact 3.0: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina
  Fact 3.1: The land Springfield occupies was originally settled by trappers and traders who came to the Sangamon River in 1818
  Fact 3.2: The settlement's first cabin was built in 1820 by John Kelly
  Fact 3.3: The first cabin was located at what is now the northwest corner of Second Street and Jefferson Street
  Fact 3.4: In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities
  Fact 3.5: Settlers came to the city from Kentucky, Virginia, and as far as North Carolina
  Fact 3.6: By 1832, Senator Calhoun had fallen out of favor with the public
  Fact 3.7: In 1832, the town renamed itself Springfield after Springfield, Massachusetts
  Fact 3.8: At that time, Springfield, Massachusetts was comparable to modern-day Silicon Valley
  Fact 3.9: Springfield, Massachusetts was known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory
  Fact 3.10: Springfield, Massachusetts had built itself from a frontier outpost to national power through ingenuity
  Fact 3.11: The newly named Springfield, Illinois sought to emulate Springfield, Massachusetts
  Fact 3.12: Kaskaskia was the first capital of the Illinois Territory from its organization in 1809
  Fact 3.13: Kaskaskia remained the capital through statehood in 1818 and through the first year as a state in 1819
  Fact 3.14: Vandalia was the second state capital of Illinois from 1819 to 1839
  Fact 3.15: Springfield became the third and current capital of Illinois in 1839
  Fact 3.16: The designation of Springfield as capital was largely due to the efforts of Abraham Lincoln and his associates
  Fact 3.17: Lincoln and his associates were nicknamed the "Long Nine"
  Fact 3.18: The Long Nine had a combined height of 54 feet (16 m)

Retrieved items:
<item 1>
East Jersey
The Province of East Jersey, along with the Province of West Jersey, between 1674 and 1702 in accordance with the Quintipartite Deed were two distinct political
divisions of the Province of New Jersey, which became the U.S. state of New Jersey. The two provinces were amalgamated in 1702. East Jersey's capital was
located at Perth Amboy. Determination of an exact location for a border between West Jersey and East Jersey was often a matter of dispute.
</item 1>

<item 2>
Columbus (town), Wisconsin
Columbus is a town in Columbia County, Wisconsin, United States. The population was 711 at the 2000 census. The city of Columbus lies mostly with the town
boundaries.
</item 2>

<item 3>
WIZE
WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The
station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
</item 3>

<item 4>
Jacksonville, Florida
Spain ceded Florida to the British in 1763 after the French and Indian War, and the British soon constructed the King's Road connecting St. Augustine to
Georgia. The road crossed the St. Johns River at a narrow point, which the Seminole called Wacca Pilatka and the British called the Cow Ford or Cowford; these
names ostensibly reflect the fact that cattle were brought across the river there. The British introduced the cultivation of sugar cane, indigo and fruits as
well the export of lumber. As a result, the northeastern Florida area prospered economically more than it had under the Spanish. Britain ceded control of the
territory back to Spain in 1783, after its defeat in the American Revolutionary War, and the settlement at the Cow Ford continued to grow. After Spain ceded the
Florida Territory to the United States in 1821, American settlers on the north side of the Cow Ford decided to plan a town, laying out the streets and plats.
They soon named the town Jacksonville, after Andrew Jackson. Led by Isaiah D. Hart, residents wrote a charter for a town government, which was approved by the
Florida Legislative Council on February 9, 1832.
</item 4>

<item 5>
Ohio
On February 19, 1803, U.S. President Thomas Jefferson signed an act of Congress that approved Ohio's boundaries and constitution. However, Congress had never
passed a resolution formally admitting Ohio as the 17th state. The current custom of Congress declaring an official date of statehood did not begin until 1812,
with Louisiana's admission as the 18th state. Although no formal resolution of admission was required, when the oversight was discovered in 1953, Ohio
congressman George H. Bender introduced a bill in Congress to admit Ohio to the Union retroactive to March 1, 1803, the date on which the Ohio General Assembly
first convened. At a special session at the old state capital in Chillicothe, the Ohio state legislature approved a new petition for statehood that was
delivered to Washington, D.C. on horseback. On August 7, 1953 (the year of Ohio's 150th anniversary), President Eisenhower signed a congressional joint
resolution that officially declared March 1, 1803, the date of Ohio's admittance into the Union.
</item 5>

<item 6>
Zilwaukee, Michigan
Zilwaukee is a city in Saginaw County in the U.S. state of Michigan. The 2010 Census places the population at 1,658. The city is adjacent to and was created
from Zilwaukee Township. It is the home of the Zilwaukee Bridge.
</item 6>

<item 7>
Jackson Township, Randolph County, Indiana
Jackson Township is one of eleven townships in Randolph County, Indiana, United States. As of the 2010 census, its population was 619 and it contained 250
housing units.
</item 7>

<item 8>
Mississippi
Mississippi ( (listen)) is a state located in the southeastern region of the United States. Mississippi is the 32nd largest and 34th-most populous of the 50
United States. Mississippi is bordered to north by Tennessee, to the east by Alabama, to the south by the Gulf of Mexico, to the southwest by Louisiana, and to
the northwest by Arkansas.  Mississippi's western boundary is largely defined by the Mississippi River.  Jackson is both the state's capital and largest city.
Greater Jackson, with an estimated population of 580,166 in 2018, is the most populous metropolitan area in Mississippi and the 95th-most populous in the United
States.
</item 8>

<item 9>
Springfield, Illinois
Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a
state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The
designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
</item 9>

<item 10>
Jackie Jackson (album)
Jackie Jackson is the self-titled debut album from Jackie Jackson, the eldest member of The Jackson 5, released on Motown Records. It was arranged by Eddy
Manson, Gene Page and The Corporation.
</item 10>
=== END ITEM id=4e339184ce9e0e2f ===

=== ITEM id=dcfd040c3f813a57 ===
Gold sentences and facts:
Sentence 0: The economic structure of the Empire was defined by its geopolitical structure. The Ottoman Empire stood between the West and the East, thus blocking the land route eastward and forcing Spanish and Portuguese navigators to set sail in search of a new route to the Orient. The Empire controlled the spice route that Marco Polo once used. When Vasco da Gama bypassed Ottoman controlled routes and established direct trade links with India in 1498, and Christopher Columbus first journeyed to the Bahamas in 1492, the Ottoman Empire was at its zenith.
  Fact 0.0: The economic structure of the Empire was defined by its geopolitical structure.
  Fact 0.1: The Ottoman Empire stood between the West and the East.
  Fact 0.2: The Ottoman Empire blocked the land route eastward.
  Fact 0.3: The blocking of the land route eastward by the Ottoman Empire forced Spanish and Portuguese navigators to set sail in search of a new route to the Orient.
  Fact 0.4: The Empire controlled the spice route that Marco Polo once used.
  Fact 0.5: Vasco da Gama bypassed Ottoman controlled routes and established direct trade links with India in 1498.
  Fact 0.6: Christopher Columbus first journeyed to the Bahamas in 1492.
  Fact 0.7: The Ottoman Empire was at its zenith when Vasco da Gama established direct trade links with India in 1498.
  Fact 0.8: The Ottoman Empire was at its zenith when Christopher Columbus first journeyed to the Bahamas in 1492.
Sentence 1: In the Footsteps of Marco Polo is a 2008 PBS documentary film detailing Denis Belliveau and Francis O'Donnell's 1993 retracing of Marco Polo's journey from Venice to Anatolia, Persia, India and China. The movie documents the first quest "to visit and document every region Marco Polo claimed to have traveled" using only land and sea methods of transportation. Mike Hale of "The New York Times" writes that the documentary includes how Belliveau and O'Donnell "encountered Mongol horsemen and hostile Chinese security officers and survived a firefight between Afghan factions. In the spirit of Polo's journey -- and to prove a point regarding the authenticity of his account -- they disdained airplanes, traveling by foot, on horses and camels and by jeep, boat and train." A text by the same name as the video, "In the Footsteps of Marco Polo", written by Belliveau and O'Donnell, and published by Rowman & Littlefield, serves as a companion to the documentary film. "In the Footsteps of Marco Polo" has been used by Belliveau to create a unique interdisciplinary educational curriculum that he presents at schools and libraries across the United States and internationally.
  Fact 1.0: In the Footsteps of Marco Polo is a 2008 PBS documentary film.
  Fact 1.1: The film details Denis Belliveau and Francis O'Donnell's 1993 retracing of Marco Polo's journey from Venice to Anatolia, Persia, India and China.
  Fact 1.2: The film documents the first quest "to visit and document every region Marco Polo claimed to have traveled".
  Fact 1.3: The quest used only land and sea methods of transportation.
  Fact 1.4: Mike Hale of "The New York Times" writes that the documentary includes how Belliveau and O'Donnell "encountered Mongol horsemen and hostile Chinese security officers and survived a firefight between Afghan factions."
  Fact 1.5: Mike Hale of "The New York Times" writes that, in the spirit of Polo's journey and to prove a point regarding the authenticity of his account, Belliveau and O'Donnell "disdained airplanes, traveling by foot, on horses and camels and by jeep, boat and train."
  Fact 1.6: "In the Footsteps of Marco Polo" is a text by the same name as the video.
  Fact 1.7: The text was written by Belliveau and O'Donnell.
  Fact 1.8: The text was published by Rowman & Littlefield.
  Fact 1.9: The text serves as a companion to the documentary film.
  Fact 1.10: Belliveau has used the text to create a unique interdisciplinary educational curriculum.
  Fact 1.11: Belliveau presents the curriculum at schools and libraries across the United States and internationally.
Sentence 2: In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time. The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350 to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77 killed 50,000 in Venice, almost a third of the population. Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
  Fact 2.0: In 1466, perhaps 40,000 people died of the plague in Paris.
  Fact 2.1: During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
  Fact 2.2: The Black Death ravaged Europe for three years before it continued on into Russia.
  Fact 2.3: The plague was present somewhere in Russia 25 times between 1350 and 1490.
  Fact 2.4: Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665.
  Fact 2.5: The London plague epidemics reduced its population by 10 to 30% during those years.
  Fact 2.6: Over 10% of Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664.
  Fact 2.7: Plague occurred in Venice 22 times between 1361 and 1528.
  Fact 2.8: The plague of 1576–77 killed 50,000 in Venice, almost a third of the population.
  Fact 2.9: The Italian Plague of 1629–1631 was a late outbreak in central Europe.
  Fact 2.10: The Italian Plague of 1629–1631 is associated with troop movements during the Thirty Years' War.
  Fact 2.11: The Great Plague of Vienna in 1679 was a late outbreak in central Europe.
  Fact 2.12: Over 60% of Norway's population died in 1348–50.
  Fact 2.13: The last plague outbreak ravaged Oslo in 1654.

Retrieved items:
<item 1>
Black Death
The Black Death ravaged much of the Islamic world. Plague was present in at least one location in the Islamic world virtually every year between 1500 and 1850.
Plague repeatedly struck the cities of North Africa. Algiers lost 30 to 50 thousand inhabitants to it in 1620–21, and again in 1654–57, 1665, 1691, and 1740–42.
Plague remained a major event in Ottoman society until the second quarter of the 19th century. Between 1701 and 1750, thirty-seven larger and smaller epidemics
were recorded in Constantinople, and an additional thirty-one between 1751 and 1800. Baghdad has suffered severely from visitations of the plague, and sometimes
two-thirds of its population has been wiped out.
</item 1>

<item 2>
Black Death
Epidemics that may have included plague killed an estimated 25 million Chinese and other Asians during the 15 years before it reached Constantinople in 1347.
</item 2>

<item 3>
Black Death
The plague disease, caused by Yersinia pestis, is enzootic (commonly present) in populations of fleas carried by ground rodents, including marmots, in various
areas including Central Asia, Kurdistan, Western Asia, Northern India and Uganda. Due to climate change in Asia, rodents began to flee the dried out grasslands
to more populated areas, spreading the disease. Nestorian graves dating to 1338 -- 1339 near Lake Issyk Kul in Kyrgyzstan have inscriptions referring to plague
and are thought by many epidemiologists to mark the outbreak of the epidemic, from which it could easily have spread to China and India. In October 2010,
medical geneticists suggested that all three of the great waves of the plague originated in China. In China, the 13th - century Mongol conquest caused a decline
in farming and trading. However, economic recovery had been observed at the beginning of the 14th century. In the 1330s, a large number of natural disasters and
plagues led to widespread famine, starting in 1331, with a deadly plague arriving soon after.
</item 3>

<item 4>
Black Death
The Black Death is thought to have originated in the arid plains of Central Asia, where it then travelled along the Silk Road, reaching Crimea by 1343. From
there, it was most likely carried by Oriental rat fleas living on the black rats that were regular passengers on merchant ships. Spreading throughout the
Mediterranean and Europe, the Black Death is estimated to have killed 30 -- 60% of Europe's total population. In total, the plague may have reduced the world
population from an estimated 450 million down to 350 -- 375 million in the 14th century. The world population as a whole did not recover to pre-plague levels
until the 17th century. The plague recurred occasionally in Europe until the 19th century.
</item 4>

<item 5>
European colonisation of Southeast Asia
The spice trade was made possible by the maritime trade route. In 1498, the Portuguese navigator, Vasco da Gama, sailed round the Cape of Good Hope and opened
up a sea route from Europe to India. Bringing home samples of exotic oriental products, da Gama greatly increased European interest in the new trade route and
the new trade route quickly facilitated the expansion of trade. Eventually, the Dutch wrestled control of it from the Portuguese in the 17th century, and in the
18th century, the British gained control of it from the Dutch. Nevertheless, the spice route greatly increased trading activities, deepened the economic
relations between Europe and Southeast Asia and as a result, more European merchants found their way to Southeast Asia.
</item 5>

<item 6>
Spice trade
The first country to attempt to circumnavigate Africa was Portugal, which had, since the early 15th century, begun to explore northern Africa under Henry the
Navigator. Emboldened by these early successes and eyeing a lucrative monopoly on a possible sea route to the Indies the Portuguese first crossed the Cape of
Good Hope in 1488 on an expedition led by Bartolomeu Dias. Just nine years later in 1497 on the orders of Manuel I of Portugal, four vessels under the command
of navigator Vasco da Gama rounded the Cape of Good Hope, continuing to the eastern coast of Africa to Malindi to sail across the Indian Ocean to Calicut, on
the Malabar Coast. in south India -- the capital of the local Zamorin rulers. The wealth of the Indies was now open for the Europeans to explore; the Portuguese
Empire was the earliest European seaborne empire to grow from the spice trade.
</item 6>

<item 7>
Ottoman Empire
Economic and political migrations made an impact across the empire. For example, the Russian and Austria-Habsburg annexation of the Crimean and Balkan regions
respectively saw large influxes of Muslim refugees – 200,000 Crimean Tartars fleeing to Dobruja. Between 1783 and 1913, approximately 5–7 million refugees
flooded into the Ottoman Empire, at least 3.8 million of whom were from Russia. Some migrations left indelible marks such as political tension between parts of
the empire (e.g. Turkey and Bulgaria) whereas centrifugal effects were noticed in other territories, simpler demographics emerging from diverse populations.
Economies were also impacted with the loss of artisans, merchants, manufacturers and agriculturists. Since the 19th century, a large proportion of Muslim
peoples from the Balkans emigrated to present-day Turkey. These people are called Muhacir. By the time the Ottoman Empire came to an end in 1922, half of the
urban population of Turkey was descended from Muslim refugees from Russia.
</item 7>

<item 8>
Ottoman Empire
The economic structure of the Empire was defined by its geopolitical structure. The Ottoman Empire stood between the West and the East, thus blocking the land
route eastward and forcing Spanish and Portuguese navigators to set sail in search of a new route to the Orient. The Empire controlled the spice route that
Marco Polo once used. When Vasco da Gama bypassed Ottoman controlled routes and established direct trade links with India in 1498, and Christopher Columbus
first journeyed to the Bahamas in 1492, the Ottoman Empire was at its zenith.
</item 8>

<item 9>
Black Death
In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350
to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of
Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77
killed 50,000 in Venice, almost a third of the population.
</item 9>

<item 10>
Black Death
Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great
Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
</item 10>
=== END ITEM id=dcfd040c3f813a57 ===
