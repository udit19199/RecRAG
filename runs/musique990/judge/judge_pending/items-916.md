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

This file has 7 items.

=== ITEM id=ae3f7dabc2787a19 ===
Gold sentences and facts:
Sentence 0: Tucson (/ˈtuːsɒn/ /tuːˈsɒn/) is a city and the county seat of Pima County, Arizona, United States, and home to the University of Arizona. The 2010 United States Census put the population at 520,116, while the 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544. The Tucson MSA forms part of the larger Tucson-Nogales combined statistical area (CSA), with a total population of 980,263 as of the 2010 Census. Tucson is the second-largest populated city in Arizona behind Phoenix, both of which anchor the Arizona Sun Corridor. The city is  located 108 miles (174 km) southeast of Phoenix and 60 mi (97 km) north of the U.S.-Mexico border. Tucson is the 33rd largest city and the 59th largest metropolitan area in the United States. Roughly 150 Tucson companies are involved in the design and manufacture of optics and optoelectronics systems, earning Tucson the nickname Optics Valley.
  Fact 0.0: Tucson is a city and the county seat of Pima County, Arizona, United States.
  Fact 0.1: Tucson is home to the University of Arizona.
  Fact 0.2: The 2010 United States Census put the population of Tucson at 520,116.
  Fact 0.3: The 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544.
  Fact 0.4: The Tucson MSA forms part of the larger Tucson-Nogales combined statistical area (CSA).
  Fact 0.5: The Tucson-Nogales CSA had a total population of 980,263 as of the 2010 Census.
  Fact 0.6: Tucson is the second-largest populated city in Arizona, behind Phoenix.
  Fact 0.7: Phoenix and Tucson both anchor the Arizona Sun Corridor.
  Fact 0.8: Tucson is located 108 miles (174 km) southeast of Phoenix.
  Fact 0.9: Tucson is located 60 mi (97 km) north of the U.S.-Mexico border.
  Fact 0.10: Tucson is the 33rd largest city in the United States.
  Fact 0.11: Tucson is the 59th largest metropolitan area in the United States.
  Fact 0.12: Roughly 150 Tucson companies are involved in the design and manufacture of optics and optoelectronics systems.
  Fact 0.13: Tucson earned the nickname Optics Valley.
Sentence 1: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career victory for Indy legend Mario Andretti (1993).
  Fact 1.0: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016.
  Fact 1.1: The revived race was held on Saturday night under the lights.
  Fact 1.2: Phoenix is long considered a popular Indy car track.
  Fact 1.3: Phoenix has a rich history of open wheel races.
  Fact 1.4: Phoenix's open wheel history includes a spectacular crash involving Johnny Rutherford in 1980.
  Fact 1.5: Phoenix's open wheel history includes the final career victory for Indy legend Mario Andretti in 1993.
Sentence 2: Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German American, African American, and Native American.
  Fact 2.0: Charles Mingus was born in Nogales, Arizona.
  Fact 2.1: Charles Mingus's father, Charles Mingus Sr., was a sergeant in the U.S. Army.
  Fact 2.2: Charles Mingus was largely raised in the Watts area of Los Angeles.
  Fact 2.3: Charles Mingus's maternal grandfather was a Chinese British subject from Hong Kong.
  Fact 2.4: Charles Mingus's maternal grandmother was an African-American from the southern United States.
  Fact 2.5: Charles Mingus was the third great-grandson of the family's founding patriarch.
  Fact 2.6: The family's founding patriarch was, by most accounts, a German immigrant.
  Fact 2.7: Charles Mingus's ancestors included German American, African American, and Native American people.
Sentence 3: Jazz Portraits: Mingus in Wonderland is a live album by jazz bassist and composer Charles Mingus recorded in 1959 and released on the United Artists label. The original release was titled Jazz Portraits and a subsequent edition titled Wonderland.
  Fact 3.0: Jazz Portraits: Mingus in Wonderland is a live album by jazz bassist and composer Charles Mingus.
  Fact 3.1: Jazz Portraits: Mingus in Wonderland was recorded in 1959.
  Fact 3.2: Jazz Portraits: Mingus in Wonderland was released on the United Artists label.
  Fact 3.3: The original release of the album was titled Jazz Portraits.
  Fact 3.4: A subsequent edition of the album was titled Wonderland.

Retrieved items:
<item 1>
Phoenix, Arizona
Phoenix has a subtropical desert climate (Köppen climate classification BWh), typical of the Sonoran Desert. Phoenix has long, extremely hot summers and short,
mild to warm winters. The city is located within the sunniest region in the world. Measuring 3,872 hours of bright sunshine annually, Phoenix receives the most
sunshine of any major city on Earth. Average high temperatures in summer are the hottest of any major city in the United States. On average, there are 107 days
annually with a high of at least 100 ° F (38 ° C) including most days from late May through early October. Highs top 110 ° F (43 ° C) an average of 18 days
during the year. On June 26, 1990, the temperature reached an all - time recorded high of 122 ° F (50 ° C). Despite the city's claim to the most extreme heat in
summer, however, it does not have the highest average annual temperature in the contiguous United States. In that respect, it comes second to Miami; Phoenix has
an average daily temperature of 75 ° F (24 ° C), compared to Miami's 77 ° F (25 ° C).
</item 1>

<item 2>
Jazz Portraits: Mingus in Wonderland
Jazz Portraits: Mingus in Wonderland is a live album by jazz bassist and composer Charles Mingus recorded in 1959 and released on the United Artists label. The
original release was titled Jazz Portraits and a subsequent edition titled Wonderland.
</item 2>

<item 3>
The Jazz Experiments of Charlie Mingus
The Jazz Experiments of Charlie Mingus is an album by jazz bassist and composer Charles Mingus released on the Bethlehem label. The album is a compilation of
tracks originally released by Period Records as two 10-inch LP's entitled Jazzical Moods and co-credited to John LaPorta.
</item 3>

<item 4>
2018 Indianapolis 500
On a restart on 194, Oriol Servià, Stefan Wilson, and Jack Harvey were all attempting to stretch their fuel to the finish, gambling on a late caution, and a
possible surprise victory. However, with four laps to go, both Wilson and Harvey were forced to pit for fuel, as was Servià a lap later. Will Power took the
lead and cruised to victory, having led 59 laps. Polesitter Ed Carpenter led 65 laps and finished second, his best - career Indy finish. 2016 winner Alexander
Rossi had an outstanding charge from 32nd to 4th, leading one lap during the race. Power became the first driver to win both the IndyCar Grand Prix and the
Indianapolis 500, as well as the first driver to sweep both in the same year.
</item 4>

<item 5>
A Modern Jazz Symposium of Music and Poetry
A Modern Jazz Symposium of Music and Poetry is an album by jazz bassist Charles Mingus. In spite of the title, the album does not contain any poetry. "Scenes in
the City", however, includes narration performed by Mel Stewart and written by actor Lonne Elder with assistance from Langston Hughes. The composition "Duke's
Choice" re-appears, in updated form, as "I X Love" on the 1963 album "Mingus Mingus Mingus Mingus Mingus". "Nouroog", "Duke's Choice" and "Slippers" form the
basis of the suite "Open Letter to Duke" on "Mingus Ah Um".
</item 5>

<item 6>
Desert Diamond West Valley Phoenix Grand Prix
After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a
popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career
victory for Indy legend Mario Andretti (1993).
</item 6>

<item 7>
Tucson, Arizona
Tucson is located 118 mi (190 km) southeast of Phoenix and 60 mi (97 km) north of the United States - Mexico border. The 2010 United States Census puts the
city's population at 520,116 with a metropolitan area population at 980,263. In 2009, Tucson ranked as the 32nd largest city and 52nd largest metropolitan area
in the United States. A major city in the Arizona Sun Corridor, Tucson is the largest city in southern Arizona, the second largest in the state after Phoenix.
It is also the largest city in the area of the Gadsden Purchase. As of 2015, The Greater Tucson Metro area has exceeded a population of 1 million.
</item 7>

<item 8>
Mingus Plays Piano
Mingus Plays Piano is a 1963 solo jazz album by Charles Mingus. The album is notable for Mingus's departure from his usual role as composer and double-bassist
in ensemble recordings, instead playing piano without any additional musicians.
</item 8>

<item 9>
Mingus Three
Mingus Three (also referred to as Trio) is an album by American bassist, composer and bandleader Charles Mingus with pianist Hampton Hawes and drummer Dannie
Richmond which was recorded in 1957 and first released on the Jubilee label.
</item 9>

<item 10>
Charles Mingus
Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los
Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United
States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German
American, African American, and Native American.
</item 10>
=== END ITEM id=ae3f7dabc2787a19 ===

=== ITEM id=83f1088f92c27759 ===
Gold sentences and facts:
Sentence 0: Forest Acres is a city in Richland County, South Carolina, United States. The population was 10,361 at the 2010 census. It is part of the Columbia, South Carolina, Metropolitan Statistical Area.
  Fact 0.0: Forest Acres is a city in Richland County, South Carolina, United States.
  Fact 0.1: The population of Forest Acres was 10,361 at the 2010 census.
  Fact 0.2: Forest Acres is part of the Columbia, South Carolina, Metropolitan Statistical Area.
Sentence 1: WWNQ is a radio station licensed to Forest Acres, South Carolina, serving the Columbia, South Carolina market. Owned by Midlands Media Group LLC, the station broadcasts a country music format branded as 94.3 The Dude.
  Fact 1.0: WWNQ is a radio station licensed to Forest Acres, South Carolina.
  Fact 1.1: WWNQ serves the Columbia, South Carolina market.
  Fact 1.2: WWNQ is owned by Midlands Media Group LLC.
  Fact 1.3: WWNQ broadcasts a country music format.
  Fact 1.4: WWNQ's country music format is branded as 94.3 The Dude.
Sentence 2: Although the city lost the status of state capital to Columbia in 1786, Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years. The invention of the cotton gin in 1793 revolutionized the processing of this crop, making short-staple cotton profitable. It was more easily grown in the upland areas, and cotton quickly became South Carolina's major export commodity. The Piedmont region was developed into cotton plantations, to which the sea islands and Lowcountry were already devoted. Slaves were also the primary labor force within the city, working as domestics, artisans, market workers, and laborers.
  Fact 2.0: Charleston lost the status of state capital to Columbia in 1786.
  Fact 2.1: Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years.
  Fact 2.2: The invention of the cotton gin in 1793 revolutionized the processing of cotton.
  Fact 2.3: The cotton gin made short-staple cotton profitable.
  Fact 2.4: Short-staple cotton was more easily grown in the upland areas.
  Fact 2.5: Cotton quickly became South Carolina's major export commodity.
  Fact 2.6: The Piedmont region was developed into cotton plantations.
  Fact 2.7: The sea islands and Lowcountry were already devoted to cotton plantations.
  Fact 2.8: Slaves were the primary labor force within Charleston.
  Fact 2.9: Slaves in Charleston worked as domestics, artisans, market workers, and laborers.
Sentence 3: The Peace Center is a performing arts center located in Greenville, South Carolina. It is composed of a concert hall, theater, and amphitheatre. It is located adjacent to Falls Park. It hosts over 300 events each year, including classical music, Broadway shows, and appearances by popular artists such as David Copperfield.
  Fact 3.0: The Peace Center is a performing arts center located in Greenville, South Carolina.
  Fact 3.1: The Peace Center is composed of a concert hall, theater, and amphitheatre.
  Fact 3.2: The Peace Center is located adjacent to Falls Park.
  Fact 3.3: The Peace Center hosts over 300 events each year.
  Fact 3.4: The Peace Center hosts classical music events.
  Fact 3.5: The Peace Center hosts Broadway shows.
  Fact 3.6: The Peace Center hosts appearances by popular artists such as David Copperfield.

Retrieved items:
<item 1>
KQSC
KQSC (1530 AM) is a radio station licensed to broadcast from Colorado Springs, Colorado, United States, with a daytime power of 15,000 watts, and can be heard
by day from the outskirts of Denver to the state's border with New Mexico.
</item 1>

<item 2>
WFFG-FM
WFFG-FM (100.3 FM), known as "Froggy 100.3", is a country music radio station in the United States, licensed to Warrensburg, New York, and owned by Pamal
Broadcasting. The station broadcasts 24 hours a day on 100.3 MHz with 1,450 watts effective radiated power from a transmitter located near Black Spruce mountain
in the town of Warrensburg, Warren County, New York. (shared with WCKM-FM, WCQL and the former location of WNYQ, now WQSH in the Albany market), and serves the
Adirondack Region and the Capital District of New York.
</item 2>

<item 3>
KRSU (FM)
KRSU (88.5 FM) is a radio station licensed to Appleton, Minnesota. The station is owned by Minnesota Public Radio (MPR), and airs MPR's "Classical Music
Network", originating from KSJN in Minneapolis/St. Paul.
</item 3>

<item 4>
WIZE
WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The
station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
</item 4>

<item 5>
KAPE
KAPE (1550 AM, "Cape Radio 1550") is an American radio station licensed to serve the community of Cape Girardeau, Missouri. The station is owned by Withers
Broadcasting and the broadcast license is held by Withers Broadcasting Company of Missouri, LLC.
</item 5>

<item 6>
WOKH
WOKH (102.7 FM) is a radio station licensed to serve Springfield, Kentucky, as well as Lebanon, Kentucky and Bardstown, Kentucky. The station is owned by WBRT,
through licensee Bardstown Radio Team, LLC. It airs an Adult Contemporary music format.
</item 6>

<item 7>
WEKL
WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to
Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia
owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
</item 7>

<item 8>
WCNV
WCNV is a Public Radio formatted broadcast radio station licensed to Heathsville, Virginia, serving the Kilmarnock/Warsaw area. WCNV is owned and operated by
Commonwealth Public Broadcasting Corporation and is a repeater station of WCVE-FM.
</item 8>

<item 9>
KFRU
KFRU (1400 AM) is a radio station located in Columbia, Missouri, broadcasting with 1 kW of power. Its programming format consists primarily of news, talk and
sports. The station is licensed to Cumulus Media.
</item 9>

<item 10>
Peace Center
The Peace Center is a performing arts center located in Greenville, South Carolina. It is composed of a concert hall, theater, and amphitheatre. It is located
adjacent to Falls Park. It hosts over 300 events each year, including classical music, Broadway shows, and appearances by popular artists such as David
Copperfield.
</item 10>
=== END ITEM id=83f1088f92c27759 ===

=== ITEM id=16da1b5b9bc9d5b2 ===
Gold sentences and facts:
Sentence 0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming an attitude of economic independence in regard to the Portuguese.
  Fact 0.0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly.
  Fact 0.1: The Portuguese discovered the Cape of Good Hope in 1488.
  Fact 0.2: The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century.
  Fact 0.3: The Somali Muslim Ajuran Empire was allied with the Ottomans.
  Fact 0.4: The Ajuran Empire defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern.
  Fact 0.5: The Ajuran Empire's new coinage proclaimed an attitude of economic independence in regard to the Portuguese.
Sentence 1: A Lim is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
  Fact 1.0: A Lim is a village in south-eastern Laos.
  Fact 1.1: A Lim is near the border with Vietnam.
  Fact 1.2: A Lim is located in Kaleum District in Sekong Province.
Sentence 2: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 2.0: The Toungoo dynasty regrouped and defeated the Portuguese in 1613.
  Fact 2.1: The Toungoo dynasty defeated Siam in 1614.
  Fact 2.2: The Toungoo dynasty restored a smaller, more manageable kingdom.
  Fact 2.3: The restored Toungoo kingdom encompassed Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 2.4: The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century.
  Fact 2.5: The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 2.6: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 2.7: Trade and secular administrative reforms of the Toungoo kings built a prosperous economy for more than 80 years.
  Fact 2.8: From the 1720s onward, the Toungoo kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 2.9: From the 1720s onward, the Toungoo kingdom faced a nagging rebellion in Lan Na.
  Fact 2.10: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 2.11: Hanthawaddy forces sacked Ava in 1752.
  Fact 2.12: The sacking of Ava in 1752 ended the 266-year-old Toungoo Dynasty.
Sentence 3: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 3.0: Myanmar is also known as Burma.
  Fact 3.1: Myanmar is the northwestern-most country of mainland Southeast Asia.
  Fact 3.2: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 3.3: Myanmar lies along the Indian and Eurasian Plates.
  Fact 3.4: Myanmar lies to the southeast of the Himalayas.
  Fact 3.5: The Bay of Bengal is to the west of Myanmar.
  Fact 3.6: The Andaman Sea is to the south of Myanmar.
  Fact 3.7: Myanmar is strategically located near major Indian Ocean shipping lanes.

Retrieved items:
<item 1>
Mali
In the late 14th century, the Songhai gradually gained independence from the Mali Empire and expanded, ultimately subsuming the entire eastern portion of the
Mali Empire. The Songhai Empire's eventual collapse was largely the result of a Moroccan invasion in 1591, under the command of Judar Pasha. The fall of the
Songhai Empire marked the end of the region's role as a trading crossroads. Following the establishment of sea routes by the European powers, the trans-Saharan
trade routes lost significance.
</item 1>

<item 2>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 2>

<item 3>
Somalis
Somali people in the Horn of Africa are divided among different countries (Somalia, Djibouti, Ethiopia, and northeastern Kenya) that were artificially and some
might say arbitrarily partitioned by the former imperial powers. Pan-Somalism is an ideology that advocates the unification of all ethnic Somalis once part of
Somali empires such as the Ajuran Empire, the Adal Sultanate, the Gobroon Dynasty and the Dervish State under one flag and one nation. The Siad Barre regime
actively promoted Pan-Somalism, which eventually led to the Ogaden War between Somalia on one side, and Ethiopia, Cuba and the Soviet Union on the other.
</item 3>

<item 4>
Somalis
The birth of Islam on the opposite side of Somalia's Red Sea coast meant that Somali merchants, sailors and expatriates living in the Arabian Peninsula
gradually came under the influence of the new religion through their converted Arab Muslim trading partners. With the migration of fleeing Muslim families from
the Islamic world to Somalia in the early centuries of Islam and the peaceful conversion of the Somali population by Somali Muslim scholars in the following
centuries, the ancient city-states eventually transformed into Islamic Mogadishu, Berbera, Zeila, Barawa and Merca, which were part of the Berberi civilization.
The city of Mogadishu came to be known as the City of Islam, and controlled the East African gold trade for several centuries.
</item 4>

<item 5>
Somalis
The history of Islam in Somalia is as old as the religion itself. The early persecuted Muslims fled to various places in the region, including the city of Zeila
in modern-day northern Somalia, so as to seek protection from the Quraysh. Somalis were among the first populations on the continent to embrace Islam. With very
few exceptions, Somalis are entirely Muslims, the majority belonging to the Sunni branch of Islam and the Shafi`i school of Islamic jurisprudence, although a
few are also adherents of the Shia Muslim denomination.
</item 5>

<item 6>
Somalis
Following World War II, Britain retained control of both British Somaliland and Italian Somaliland as protectorates. In 1945, during the Potsdam Conference, the
United Nations granted Italy trusteeship of Italian Somaliland, but only under close supervision and on the condition — first proposed by the Somali Youth
League (SYL) and other nascent Somali political organizations, such as Hizbia Digil Mirifle Somali (HDMS) and the Somali National League (SNL) — that Somalia
achieve independence within ten years. British Somaliland remained a protectorate of Britain until 1960.
</item 6>

<item 7>
Ogaden War
As Somalia gained military strength, Ethiopia grew weaker. In September 1974, Emperor Haile Selassie had been overthrown by the Derg (the military council),
marking a period of turmoil. The Derg quickly fell into internal conflict to determine who would have primacy. Meanwhile, various anti-Derg as well as
separatist movements began throughout the country. The regional balance of power now favoured Somalia.
</item 7>

<item 8>
Coinage of India
The Gupta Empire produced large numbers of gold coins depicting the Gupta kings performing various rituals, as well as silver coins clearly influenced by those
of the earlier Western Satraps by Chandragupta II.
</item 8>

<item 9>
Somalis
The Somali flag is an ethnic flag conceived to represent ethnic Somalis. It was created in 1954 by the Somali scholar Mohammed Awale Liban, after he had been
selected by the labour trade union of the Trust Territory of Somalia to come up with a design. Upon independence in 1960, the flag was adopted as the national
flag of the nascent Somali Republic. The five-pointed Star of Unity in the flag's center represents the Somali ethnic group inhabiting the five territories in
Greater Somalia.
</item 9>

<item 10>
Somalis
A referendum was held in neighboring Djibouti (then known as French Somaliland) in 1958, on the eve of Somalia's independence in 1960, to decide whether or not
to join the Somali Republic or to remain with France. The referendum turned out in favour of a continued association with France, largely due to a combined yes
vote by the sizable Afar ethnic group and resident Europeans. There was also widespread vote rigging, with the French expelling thousands of Somalis before the
referendum reached the polls. The majority of those who voted no were Somalis who were strongly in favour of joining a united Somalia, as had been proposed by
Mahmoud Harbi, Vice President of the Government Council. Harbi was killed in a plane crash two years later. Djibouti finally gained its independence from France
in 1977, and Hassan Gouled Aptidon, a Somali who had campaigned for a yes vote in the referendum of 1958, eventually wound up as Djibouti's first president
(1977–1991).
</item 10>
=== END ITEM id=16da1b5b9bc9d5b2 ===

=== ITEM id=d8159771e3b00e65 ===
Gold sentences and facts:
Sentence 0: The stated clauses of the Nazi-Soviet non-aggression pact were a guarantee of non-belligerence by each party towards the other, and a written commitment that neither party would ally itself to, or aid, an enemy of the other party. In addition to stipulations of non-aggression, the treaty included a secret protocol that divided territories of Romania, Poland, Lithuania, Latvia, Estonia, and Finland into German and Soviet "spheres of influence", anticipating potential "territorial and political rearrangements" of these countries. Thereafter, Germany invaded Poland on 1 September 1939. After the Soviet–Japanese ceasefire agreement took effect on 16 September, Stalin ordered his own invasion of Poland on 17 September. Part of southeastern (Karelia) and Salla region in Finland were annexed by the Soviet Union after the Winter War. This was followed by Soviet annexations of Estonia, Latvia, Lithuania, and parts of Romania (Bessarabia, Northern Bukovina, and the Hertza region). Concern about ethnic Ukrainians and Belarusians had been proffered as justification for the Soviet invasion of Poland. Stalin's invasion of Bukovina in 1940 violated the pact, as it went beyond the Soviet sphere of influence agreed with the Axis.
  Fact 0.0: The stated clauses of the Nazi-Soviet non-aggression pact were a guarantee of non-belligerence by each party towards the other.
  Fact 0.1: The Nazi-Soviet non-aggression pact included a written commitment that neither party would ally itself to, or aid, an enemy of the other party.
  Fact 0.2: The Nazi-Soviet non-aggression pact included a secret protocol that divided territories of Romania, Poland, Lithuania, Latvia, Estonia, and Finland into German and Soviet "spheres of influence".
  Fact 0.3: The secret protocol anticipated potential "territorial and political rearrangements" of these countries.
  Fact 0.4: Germany invaded Poland on 1 September 1939.
  Fact 0.5: The Soviet–Japanese ceasefire agreement took effect on 16 September.
  Fact 0.6: Stalin ordered his own invasion of Poland on 17 September, after the Soviet–Japanese ceasefire agreement took effect.
  Fact 0.7: Part of southeastern Finland (Karelia) and the Salla region were annexed by the Soviet Union after the Winter War.
  Fact 0.8: The Soviet Union annexed Estonia, Latvia, Lithuania, and parts of Romania (Bessarabia, Northern Bukovina, and the Hertza region) after the Winter War.
  Fact 0.9: Concern about ethnic Ukrainians and Belarusians had been proffered as justification for the Soviet invasion of Poland.
  Fact 0.10: Stalin's invasion of Bukovina in 1940 violated the pact.
  Fact 0.11: Stalin's invasion of Bukovina in 1940 went beyond the Soviet sphere of influence agreed with the Axis.
Sentence 1: In an effort to demonstrate peaceful intentions toward Germany, on 13 April 1941, the Soviets signed a neutrality pact with Axis power Japan. While Stalin had little faith in Japan's commitment to neutrality, he felt that the pact was important for its political symbolism, to reinforce a public affection for Germany. Stalin felt that there was a growing split in German circles about whether Germany should initiate a war with the Soviet Union. Stalin did not know that Hitler had been secretly discussing an invasion of the Soviet Union since summer 1940, and that Hitler had ordered his military in late 1940 to prepare for war in the east regardless of the parties' talks of a potential Soviet entry as a fourth Axis Power.
  Fact 1.0: On 13 April 1941, the Soviets signed a neutrality pact with Axis power Japan to demonstrate peaceful intentions toward Germany.
  Fact 1.1: Stalin had little faith in Japan's commitment to neutrality.
  Fact 1.2: Stalin felt that the 13 April 1941 pact was important for its political symbolism, to reinforce a public affection for Germany.
  Fact 1.3: Stalin felt there was a growing split in German circles about whether Germany should initiate a war with the Soviet Union.
  Fact 1.4: Stalin did not know that Hitler had been secretly discussing an invasion of the Soviet Union since summer 1940.
  Fact 1.5: Hitler had ordered his military in late 1940 to prepare for war in the east, regardless of the parties' talks of a potential Soviet entry as a fourth Axis Power.

Retrieved items:
<item 1>
Molotov–Ribbentrop Pact
On 22 August, one day after the talks broke down with France and Britain, Moscow revealed that Ribbentrop would visit Stalin the next day. This happened while
the Soviets were still negotiating with the British and French missions in Moscow. With the Western nations unwilling to accede to Soviet demands, Stalin
instead entered a secret Nazi–Soviet pact. On 24 August a 10-year non-aggression pact was signed with provisions that included: consultation, arbitration if
either party disagreed, neutrality if either went to war against a third power, no membership of a group "which is directly or indirectly aimed at the other".
</item 1>

<item 2>
Molotov–Ribbentrop Pact
Stalin's invasion of Bukovina in 1940 violated the pact, as it went beyond the Soviet sphere of influence agreed with the Axis.
</item 2>

<item 3>
Molotov–Ribbentrop Pact
The Molotov -- Ribbentrop Pact, also known as the Nazi -- Soviet Pact, the German -- Soviet Non-aggression Pact or the Nazi German - Soviet Pact of Aggression
(officially: Treaty of Non-aggression between Germany and the Union of Soviet Socialist Republics), was a neutrality pact between Nazi Germany and the Soviet
Union signed in Moscow on 23 August 1939 by foreign ministers Joachim von Ribbentrop and Vyacheslav Molotov, respectively. The pact was followed by the German -
Soviet Commercial Agreement in February 1940.
</item 3>

<item 4>
Molotov–Ribbentrop Pact
In response to the publication of the secret protocols and other secret German–Soviet relations documents in the State Department edition Nazi–Soviet Relations
(1948), Stalin published Falsifiers of History, which included the claim that, during the Pact's operation, Stalin rejected Hitler's claim to share in a
division of the world, without mentioning the Soviet offer to join the Axis. That version persisted, without exception, in historical studies, official
accounts, memoirs and textbooks published in the Soviet Union until the Soviet Union's dissolution.
</item 4>

<item 5>
Molotov–Ribbentrop Pact
Nazi Germany terminated the Molotov–Ribbentrop Pact at 03:15 on 22 June 1941 by launching a massive attack on the Soviet positions in eastern Poland which
marked the beginning of the invasion of the Soviet Union known as Operation Barbarossa. Stalin had ignored several warnings that Germany was likely to invade,
and ordered no 'full-scale' mobilization of forces although the mobilization was ongoing. After the launch of the invasion, the territories gained by the Soviet
Union as a result of the Molotov–Ribbentrop Pact were lost in a matter of weeks. Within six months, the Soviet military had suffered 4.3 million casualties, and
Germany had captured three million Soviet prisoners. The lucrative export of Soviet raw materials to Nazi Germany over the course of the Nazi–Soviet economic
relations (1934–41) continued uninterrupted until the outbreak of hostilities. The Soviet exports in several key areas enabled Germany to maintain its stocks of
rubber and grain from the first day of the invasion until October 1941.
</item 5>

<item 6>
Molotov–Ribbentrop Pact
Soviet propaganda and representatives went to great lengths to minimize the importance of the fact that they had opposed and fought against the Nazis in various
ways for a decade prior to signing the Pact. Upon signing the pact, Molotov tried to reassure the Germans of his good intentions by commenting to journalists
that "fascism is a matter of taste". For its part, Nazi Germany also did a public volte-face regarding its virulent opposition to the Soviet Union, though
Hitler still viewed an attack on the Soviet Union as "inevitable".[citation needed]
</item 6>

<item 7>
Molotov–Ribbentrop Pact
The stated clauses of the Nazi-Soviet non-aggression pact were a guarantee of non-belligerence by each party towards the other, and a written commitment that
neither party would ally itself to, or aid, an enemy of the other party. In addition to stipulations of non-aggression, the treaty included a secret protocol
that divided territories of Romania, Poland, Lithuania, Latvia, Estonia, and Finland into German and Soviet "spheres of influence", anticipating potential
"territorial and political rearrangements" of these countries. Thereafter, Germany invaded Poland on 1 September 1939. After the Soviet–Japanese ceasefire
agreement took effect on 16 September, Stalin ordered his own invasion of Poland on 17 September. Part of southeastern (Karelia) and Salla region in Finland
were annexed by the Soviet Union after the Winter War. This was followed by Soviet annexations of Estonia, Latvia, Lithuania, and parts of Romania (Bessarabia,
Northern Bukovina, and the Hertza region). Concern about ethnic Ukrainians and Belarusians had been proffered as justification for the Soviet invasion of
Poland.
</item 7>

<item 8>
Molotov–Ribbentrop Pact
In August 1940, the Soviet Union briefly suspended its deliveries under their commercial agreement after their relations were strained following disagreement
over policy in Romania, the Soviet war with Finland, Germany falling behind in its deliveries of goods under the pact and with Stalin worried that Hitler's war
with the West might end quickly after France signed an armistice. The suspension created significant resource problems for Germany. By the end of August,
relations improved again as the countries had redrawn the Hungarian and Romanian borders, settled some Bulgarian claims and Stalin was again convinced that
Germany would face a long war in the west with Britain's improvement in its air battle with Germany and the execution of an agreement between the United States
and Britain regarding destroyers and bases. However, in late August, Germany arranged its own occupation of Romania, targeting oil fields. The move raised
tensions with the Soviets, who responded that Germany was supposed to have consulted with the Soviet Union under Article III of the Molotov–Ribbentrop Pact.
</item 8>

<item 9>
Molotov–Ribbentrop Pact
In an effort to demonstrate peaceful intentions toward Germany, on 13 April 1941, the Soviets signed a neutrality pact with Axis power Japan. While Stalin had
little faith in Japan's commitment to neutrality, he felt that the pact was important for its political symbolism, to reinforce a public affection for Germany.
Stalin felt that there was a growing split in German circles about whether Germany should initiate a war with the Soviet Union. Stalin did not know that Hitler
had been secretly discussing an invasion of the Soviet Union since summer 1940, and that Hitler had ordered his military in late 1940 to prepare for war in the
east regardless of the parties' talks of a potential Soviet entry as a fourth Axis Power.
</item 9>

<item 10>
Molotov–Ribbentrop Pact
The Molotov -- Ribbentrop Pact, also known as the Nazi -- Soviet Pact, the German -- Soviet Non-aggression Pact or the Nazi German -- Soviet Pact of Aggression
(officially: Treaty of Non-aggression between Germany and the Union of Soviet Socialist Republics), was a neutrality pact between Nazi Germany and the Soviet
Union signed in Moscow on 23 August 1939 by foreign ministers Joachim von Ribbentrop and Vyacheslav Molotov, respectively. The pact was followed by the German -
Soviet Commercial Agreement in February 1940.
</item 10>
=== END ITEM id=d8159771e3b00e65 ===

=== ITEM id=b715c6517b204318 ===
Gold sentences and facts:
Sentence 0: Lisa Picard is Famous, also known as Famous, is a 2000 comedy-drama film directed by Griffin Dunne and written by Nat DeWolf & Laura Kirk. The film stars Kirk, DeWolf, Dunne, Daniel London, and a large number of famous actors in cameos as themselves.
  Fact 0.0: Lisa Picard is Famous is also known as Famous.
  Fact 0.1: Lisa Picard is Famous is a 2000 comedy-drama film.
  Fact 0.2: Lisa Picard is Famous was directed by Griffin Dunne.
  Fact 0.3: Lisa Picard is Famous was written by Nat DeWolf.
  Fact 0.4: Lisa Picard is Famous was written by Laura Kirk.
  Fact 0.5: The film Lisa Picard is Famous stars Laura Kirk.
  Fact 0.6: The film Lisa Picard is Famous stars Nat DeWolf.
  Fact 0.7: The film Lisa Picard is Famous stars Griffin Dunne.
  Fact 0.8: The film Lisa Picard is Famous stars Daniel London.
  Fact 0.9: The film Lisa Picard is Famous stars a large number of famous actors in cameos as themselves.
Sentence 1: In 1995, Griffin Dunne was nominated for an Academy Award for Best Live Action Short Film for "Duke of Groove", which he directed and co-wrote. He shared the nomination with producer Thom Colwell. Along with his producing partner, actress/producer Amy Robinson, he has produced several films including "Baby It's You", "After Hours", "Running on Empty" and "Game 6" through their company, Double Play Productions.
  Fact 1.0: Griffin Dunne was nominated in 1995 for an Academy Award for Best Live Action Short Film.
  Fact 1.1: The nominated film was "Duke of Groove".
  Fact 1.2: Griffin Dunne directed "Duke of Groove".
  Fact 1.3: Griffin Dunne co-wrote "Duke of Groove".
  Fact 1.4: Griffin Dunne shared the nomination with producer Thom Colwell.
  Fact 1.5: Griffin Dunne has produced several films with his producing partner Amy Robinson.
  Fact 1.6: Amy Robinson is an actress and producer.
  Fact 1.7: Griffin Dunne has produced "Baby It's You" through Double Play Productions.
  Fact 1.8: Griffin Dunne has produced "After Hours" through Double Play Productions.
  Fact 1.9: Griffin Dunne has produced "Running on Empty" through Double Play Productions.
  Fact 1.10: Griffin Dunne has produced "Game 6" through Double Play Productions.
  Fact 1.11: Griffin Dunne and Amy Robinson produce films through their company Double Play Productions.

Retrieved items:
<item 1>
List of actors nominated for two Academy Awards in the same year
Won Best Supporting Actress The Firm Nominated Emma Thompson Best Actress The Remains of the Day Nominated Best Supporting Actress In the Name of the Father
Nominated 2002 (75th) Julianne Moore Best Actress Far from Heaven Nominated Best Supporting Actress The Hours Nominated (77th) Jamie Foxx Best Actor Ray Academy
Award! Won Best Supporting Actor Collateral Nominated 2007 (80th) Cate Blanchett Best Actress Elizabeth: The Golden Age Nominated Best Supporting Actress I'm
Not There Nominated
</item 1>

<item 2>
Stephen Dunn (sound engineer)
Stephen Dunn (December 26, 1894 – February 3, 1980) was an American sound engineer. He won two Academy Awards in the category Best Sound Recording and was
nominated twice more in the same category.
</item 2>

<item 3>
Lisa Picard Is Famous
Lisa Picard is Famous, also known as Famous, is a 2000 comedy-drama film directed by Griffin Dunne and written by Nat DeWolf & Laura Kirk. The film stars Kirk,
DeWolf, Dunne, Daniel London, and a large number of famous actors in cameos as themselves.
</item 3>

<item 4>
84th Academy Awards
The winners were announced during the awards ceremony on February 26, 2012. The Artist was the second silent feature to win Best Picture. The 1927 film Wings
was the first such film to achieve this distinction at the inaugural awards ceremony in 1929. Moreover, it was also the first black - and - white feature to win
Best Picture since 1993's Schindler's List. Best Actor winner Jean Dujardin became the first French actor to win an Oscar. With her latest win for Best Actress,
Meryl Streep became the fifth performer to win at least three acting Oscars. At age 82, Best Supporting Actor winner Christopher Plummer also made Oscar history
by becoming the oldest ever performer to win a competitive acting Oscar.
</item 4>

<item 5>
Griffin Dunne
In 1995, Griffin Dunne was nominated for an Academy Award for Best Live Action Short Film for "Duke of Groove", which he directed and co-wrote. He shared the
nomination with producer Thom Colwell. Along with his producing partner, actress/producer Amy Robinson, he has produced several films including "Baby It's You",
"After Hours", "Running on Empty" and "Game 6" through their company, Double Play Productions.
</item 5>

<item 6>
List of actors nominated for two Academy Awards in the same year
Year (Ceremony) Actor / Actress Category Film title used in nomination Result 1938 (11th) Fay Bainter Best Actress White Banners Nominated Best Supporting
Actress Jezebel Academy Award! Won 1942 (15th) Teresa Wright Best Actress The Pride of the Yankees Nominated Best Supporting Actress Mrs. Miniver Academy Award!
Won 1944 (17th) Barry Fitzgerald Best Actor Going My Way Nominated Best Supporting Actor Academy Award! Won 1982 (55th) Jessica Lange Best Actress Frances
Nominated Best Supporting Actress Tootsie Academy Award! Won 1988 (61st) Sigourney Weaver Best Actress Gorillas in the Mist Nominated Best Supporting Actress
Working Girl Nominated 1992 (65th) Al Pacino Best Actor Scent of a Woman Academy Award! Won Best Supporting Actor Glengarry Glen Ross Nominated 1993 (66th)
Holly Hunter Best Actress The Piano Academy Award!
</item 6>

<item 7>
List of awards and nominations received by Game of Thrones
Actor Character Category Seasons 5 6 7 Peter Dinklage Tyrion Lannister Supporting Actor Won Nominated Nominated Nominated Won Nominated Won Lena Headey Cersei
Lannister Supporting Actress Nominated Nominated Nominated Nominated Diana Rigg Olenna Tyrell Guest Actress Nominated Nominated Nominated Nominated Emilia
Clarke Daenerys Targaryen Supporting Actress Nominated Nominated Nominated Kit Harington Jon Snow Supporting Actor Nominated Maisie Williams Arya Stark
Supporting Actress Nominated Max von Sydow Three - eyed Raven Guest Actor Nominated Nikolaj Coster - Waldau Jaime Lannister Supporting Actor Nominated
</item 7>

<item 8>
List of accolades received by La La Land
La La Land received 14 nominations at the 89th Academy Awards tying records for most nominations by a single film with All About Eve (1950) and Titanic (1997).
It won six, Best Director (Chazelle), Best Actress (Stone), Best Cinematography (Sandgren), Best Original Score (Hurwitz), Best Original Song (``City of Stars
''), and Best Production Design (the Wascos). At the ceremony, the film was also incorrectly announced as the winner for Best Picture (which it lost to
Moonlight) after the presenters had been given the wrong envelope, and Chazelle became the youngest winner of the Best Director award. The film garnered a
leading seven Golden Globe Award nominations -- Best Motion Picture -- Musical or Comedy, Best Director, Best Actor -- Musical or Comedy for Gosling, Best
Actress -- Musical or Comedy, Best Screenplay, Best Original Score, and Best Original Song (`` City of Stars''). Winning all of its nominations, it became the
film with the most Golden Globe Awards.
</item 8>

<item 9>
Dominique Pinon
Dominique Pinon (born 4 March 1955) is a French actor. He is known for appearing in films directed by Jean-Pierre Jeunet, often playing eccentric or grotesque
characters.
</item 9>

<item 10>
After Hours (film)
After Hours is a 1985 American black comedy film directed by Martin Scorsese, written by Joseph Minion, and starring Griffin Dunne with an ensemble cast. The
film follows Paul Hackett, portrayed by Dunne, as he experiences a series of misadventures while making his way home from New York City's SoHo district during
the night.
</item 10>
=== END ITEM id=b715c6517b204318 ===

=== ITEM id=79e7b4e66d92afd2 ===
Gold sentences and facts:
Sentence 0: Alexandria Bucephalous (also variously known as Alexandria Bucephalus, Alexandria Bucephala, Bucephala, or Bucephalia), was a city founded by Alexander the Great in memory of his beloved horse Bucephalus. Founded in May 326 BC, the town was located on the Hydaspes (Jhelum River), east of the Indus River. Bucephalus had died after the Battle of the Hydaspes in 326 BC. The garrison was settled with Greek and Iranian veterans and Pauravas locals. It had large dockyards, suggesting it was intended as a center of commerce.
  Fact 0.0: Alexandria Bucephalous, also known as Alexandria Bucephalus, Alexandria Bucephala, Bucephala, or Bucephalia, was a city founded by Alexander the Great in memory of his beloved horse Bucephalus.
  Fact 0.1: Alexandria Bucephalous was founded in May 326 BC.
  Fact 0.2: Alexandria Bucephalous was located on the Hydaspes (Jhelum River), east of the Indus River.
  Fact 0.3: Bucephalus had died after the Battle of the Hydaspes in 326 BC.
  Fact 0.4: The garrison of Alexandria Bucephalous was settled with Greek and Iranian veterans and Pauravas locals.
  Fact 0.5: Alexandria Bucephalous had large dockyards, suggesting it was intended as a center of commerce.
Sentence 1: The Hellenistic period covers the period of ancient Greek (Hellenic) history and Mediterranean history between the death of Alexander the Great in 323 BC and the emergence of the Roman Empire as signified by the Battle of Actium in 31 BC and the subsequent conquest of Ptolemaic Egypt the following year. At this time, Greek cultural influence and power was at its peak in Europe, Africa and Asia, experiencing prosperity and progress in the arts, exploration, literature, theatre, architecture, music, mathematics, philosophy, and science. For example, competitive public games took place, ideas in biology, and popular entertainment in theaters. It is often considered a period of transition, sometimes even of decadence or degeneration, compared to the enlightenment of the Greek Classical era. The Hellenistic period saw the rise of New Comedy, Alexandrian poetry, the Septuagint and the philosophies of Stoicism and Epicureanism. Greek Science was advanced by the works of the mathematician Euclid and the polymath Archimedes. The religious sphere expanded to include new gods such as the Greco-Egyptian Serapis, eastern deities such as Attis and Cybele and the Greek adoption of Buddhism.
  Fact 1.0: The Hellenistic period covers ancient Greek and Mediterranean history between the death of Alexander the Great in 323 BC and the emergence of the Roman Empire.
  Fact 1.1: The emergence of the Roman Empire is signified by the Battle of Actium in 31 BC.
  Fact 1.2: The Hellenistic period includes the subsequent conquest of Ptolemaic Egypt the following year.
  Fact 1.3: At this time, Greek cultural influence and power was at its peak in Europe, Africa and Asia.
  Fact 1.4: The Hellenistic period saw prosperity and progress in the arts, exploration, literature, theatre, architecture, music, mathematics, philosophy, and science.
  Fact 1.5: Competitive public games took place in the Hellenistic period.
  Fact 1.6: Ideas in biology advanced in the Hellenistic period.
  Fact 1.7: Popular entertainment in theaters existed in the Hellenistic period.
  Fact 1.8: The Hellenistic period is often considered a period of transition, sometimes even of decadence or degeneration, compared to the Greek Classical era.
  Fact 1.9: The Hellenistic period saw the rise of New Comedy, Alexandrian poetry, the Septuagint, and the philosophies of Stoicism and Epicureanism.
  Fact 1.10: Greek science was advanced by the mathematician Euclid and the polymath Archimedes.
  Fact 1.11: The religious sphere expanded to include new gods such as the Greco-Egyptian Serapis.
  Fact 1.12: The religious sphere included eastern deities such as Attis and Cybele.
  Fact 1.13: The Greek adoption of Buddhism is part of the religious expansion of the period.

Retrieved items:
<item 1>
William Banting
In the early 19th century, the family business of William Banting of St. James’s Street, London, was among the most eminent companies of funeral directors in
Britain. As funeral directors to the Royal Household itself, the Banting family conducted the funerals of King George III in 1820, King George IV in 1830, the
Duke of Gloucester in 1834, the Duke of Wellington in 1852, Prince Albert in 1861, Prince Leopold in 1884, Queen Victoria in 1901, and King Edward VII in 1910.
The royal undertaking warrant for the Banting family eventually ended in 1928 with the retirement of William Westport Banting.
</item 1>

<item 2>
Alexandria Bucephalous
Alexandria Bucephalous (also variously known as Alexandria Bucephalus, Alexandria Bucephala, Bucephala, or Bucephalia), was a city founded by Alexander the
Great in memory of his beloved horse Bucephalus. Founded in May 326 BC, the town was located on the Hydaspes (Jhelum River), east of the Indus River. Bucephalus
had died after the Battle of the Hydaspes in 326 BC. The garrison was settled with Greek and Iranian veterans and Pauravas locals. It had large dockyards,
suggesting it was intended as a center of commerce.
</item 2>

<item 3>
Arthur B. Hancock
Arthur Boyd Hancock (June 26, 1875 - April 1, 1957) was an American breeder of Thoroughbred racehorses who established the renowned Claiborne Farm in Paris,
Kentucky.
</item 3>

<item 4>
Aegialeus (King of Argos)
Aegialeus was identified as one of the Epigoni, who avenged their fathers' disastrous attack on the city of Thebes by retaking the city, by both Pausanias and
Hellanikos. While his father was the only one of the Seven Against Thebes who did not die in the battle, Aegialeus was the only one of the leaders of the
Epigoni who was killed when they retook the city. Laodamas, the son of Eteocles, killed him at Glisas, and he was buried at Pagae in Megaris. Adrastus died of
grief after his son's death, and Diomedes, Adrastus' grandson by his daughter Deipyle, succeeded him. Aegialeus' son was Cyanippus, who took the throne
following the exile of Diomedes. He was worshipped as a hero at Pegae in Megaris, and it was believed that his body had been conveyed thither from Thebes and
been buried there
</item 4>

<item 5>
Hieronymus of Cardia
He wrote a history of the Diadochi and their descendants, encompassing the period from the death of Alexander to the war with Pyrrhus (323–272 BC), which is one
of the chief authorities used by Diodorus Siculus (xviii.–xx.) and also by Plutarch in his life of Pyrrhus.
</item 5>

<item 6>
The Bacchanal of the Andrians
The Bacchanal of the Andrians is an oil painting by Titian. It is signed ".[aciebat]" and is dated to 1523–1526.
</item 6>

<item 7>
Gallant Fox
Gallant Fox, a bay horse with a white blaze, was foaled at Claiborne Farm in Paris, Kentucky, and was one of many leading American racehorses sired by the
French-bred stallion Sir Gallahad III. His dam was the mare Marguerite, who also produced Gallant Fox's full brother Fighting Fox, whose wins included the Grand
Union Hotel Stakes, the Wood Memorial Stakes, and the Carter Handicap. Owned by the Belair Stud of Collington, Maryland, Gallant Fox was trained by "Sunny Jim"
Fitzsimmons and ridden in his major victories by Earl Sande.
</item 7>

<item 8>
Blue Horses
Blue Horses or Die grossen blauen Pferde ("The Large Blue Horses") is a 1911 painting by German painter and printmaker Franz Marc (1880–1916).
</item 8>

<item 9>
Hellenistic period
Ptolemy's family ruled Egypt until the Roman conquest of 30 BC. All the male rulers of the dynasty took the name Ptolemy. Ptolemaic queens, some of whom were
the sisters of their husbands, were usually called Cleopatra, Arsinoe or Berenice. The most famous member of the line was the last queen, Cleopatra VII, known
for her role in the Roman political battles between Julius Caesar and Pompey, and later between Octavian and Mark Antony. Her suicide at the conquest by Rome
marked the end of Ptolemaic rule in Egypt though Hellenistic culture continued to thrive in Egypt throughout the Roman and Byzantine periods until the Muslim
conquest.
</item 9>

<item 10>
Barnabas
Although the date, place, and circumstances of his death are historically unverifiable, Christian tradition holds that Barnabas was martyred at Salamis, Cyprus,
in 61 AD. He is traditionally identified as the founder of the Cypriot Orthodox Church. The feast day of Barnabas is celebrated on June 11.
</item 10>
=== END ITEM id=79e7b4e66d92afd2 ===

=== ITEM id=b36b5191269da0ae ===
Gold sentences and facts:
Sentence 0: The Standing Rules of the Senate are the parliamentary procedures adopted by the United States Senate that govern its procedure. The Senate's power to establish rules derives from Article One, Section 5 of the United States Constitution: ``Each House may determine the rules of its proceedings... ''
  Fact 0.0: The Standing Rules of the Senate are the parliamentary procedures adopted by the United States Senate.
  Fact 0.1: The Standing Rules of the Senate govern the Senate's procedure.
  Fact 0.2: The Senate's power to establish rules derives from Article One, Section 5 of the United States Constitution.
  Fact 0.3: The Constitution states: Each House may determine the rules of its proceedings.
Sentence 1: As the 1954 congressional elections approached, and it became evident that the Republicans were in danger of losing their thin majority in both houses, Eisenhower was among those blaming the Old Guard for the losses, and took up the charge to stop suspected efforts by the right wing to take control of the GOP. Eisenhower then articulated his position as a moderate, progressive Republican: "I have just one purpose ... and that is to build up a strong progressive Republican Party in this country. If the right wing wants a fight, they are going to get it ... before I end up, either this Republican Party will reflect progressivism or I won't be with them anymore."
  Fact 1.0: As the 1954 congressional elections approached, the Republicans were in danger of losing their thin majority in both houses.
  Fact 1.1: Eisenhower was among those blaming the Old Guard for the Republican losses.
  Fact 1.2: Eisenhower took up the charge to stop suspected efforts by the right wing to take control of the GOP.
  Fact 1.3: Eisenhower articulated his position as a moderate, progressive Republican.
  Fact 1.4: Eisenhower said his one purpose was to build up a strong progressive Republican Party in this country.
  Fact 1.5: Eisenhower said that if the right wing wanted a fight, they were going to get it.
  Fact 1.6: Eisenhower said that before he ended up, either the Republican Party would reflect progressivism or he would no longer be with them.
Sentence 2: The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats. Republicans defeated five Democratic incumbents:
  Fact 2.0: The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015.
  Fact 2.1: The Republicans had not controlled the Senate since January 2007.
  Fact 2.2: The Republicans had needed a net gain of at least six seats to obtain a majority.
  Fact 2.3: The Republicans held all of their seats.
  Fact 2.4: The Republicans gained nine Democratic-held seats.
  Fact 2.5: Republicans defeated five Democratic incumbents.

Retrieved items:
<item 1>
2008 United States Senate elections
Going into these elections, the Senate consisted of 49 Democrats, 49 Republicans, and two Independents who caucused with the Democrats, giving the Democratic
caucus the slightest 51 - 49 majority. Of the seats up for election in 2008, 23 were held by Republicans and 12 by Democrats. The Republicans, who openly
conceded early on that they would n't be able to regain the majority in 2008, lost eight seats. This election was the second cycle in a row in which no seats
switched from Democratic to Republican. In addition, this was the largest Democratic Senate gain since 1986, when they also won eight seats. These elections
marked the first time since 1964 in which a Democratic presidential candidate won the White House with Senate coattails. Finally, 2008 was the first
presidential election year since 1948 in which Senate Class 2 saw net gains for the winning presidential candidate's party.
</item 1>

<item 2>
Party leaders of the United States House of Representatives
Party leaders and whips of the United States House of Representatives, also known as floor leaders, are elected by their respective parties in a closed - door
caucus by secret ballot. With the Republicans holding a majority of seats and the Democrats holding a minority, the current leaders are: Majority Leader Kevin
McCarthy, Majority Whip Steve Scalise, Minority Leader Nancy Pelosi, and Minority Whip Steny Hoyer.
</item 2>

<item 3>
114th United States Congress
The One Hundred Fourteenth United States Congress was a meeting of the legislative branch of the United States federal government, composed of the United States
Senate and the United States House of Representatives. It met in Washington, D.C. from January 3, 2015, to January 3, 2017, during the final two full years of
Barack Obama's presidency. The 2014 elections gave the Republicans control of the Senate (and control of both houses of Congress) for the first time since the
109th Congress. With 248 seats in the House of Representatives and 54 seats in the Senate, this Congress began with the largest Republican majority since the
71st Congress of 1929 -- 1931.
</item 3>

<item 4>
2014 United States Senate elections
The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since
January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats.
Republicans defeated five Democratic incumbents:
</item 4>

<item 5>
1946 United States House of Representatives elections
Truman was Vice President under President Franklin D. Roosevelt and was thrust into the presidency following Roosevelt's death. Truman did not garner the same
support as the deceased president. Democrats had controlled Congress since 1931, for 16 years, and Roosevelt had been elected to a record four terms in office.
The 1946 election resulted in Republicans picking up 55 seats to win majority control. Joseph William Martin, Jr., Republican of Massachusetts, became Speaker
of the House, exchanging places with Sam Rayburn, Democrat of Texas, who became the new Minority Leader. The Democratic defeat was the largest since they were
trounced in the 1928 pro-Republican wave that brought Herbert Hoover to power.
</item 5>

<item 6>
Party leaders of the United States House of Representatives
Starting with Republican Nicholas Longworth in 1925, and continued through the Democrats' control of the House from 1931 to 1995, save for Republican majorities
in 1947–49 and 1953–55, all majority leaders have directly ascended to the Speakership brought upon by the retirement of the incumbent. The only exceptions
during this period were Charles A. Halleck who became Republican House leader and Minority Leader from 1959 to 1965, Hale Boggs who died in a plane crash, and
Dick Gephardt who became the Democrats' House leader but as Minority Leader since his party lost control in the 1994 midterm elections. Since 1995, the only
Majority Leader to become Speaker is John Boehner, though indirectly as his party lost control in the 2006 midterms elections. He subsequently served as
Republican House leader and Minority Leader from 2007 to 2011 and then was elected Speaker when the House reconvened in 2011.
</item 6>

<item 7>
Party leaders of the United States House of Representatives
The current Minority Leader Nancy Pelosi, of the United States House of Representatives serves as floor leader of the opposition party, and is the counterpart
to the Majority Leader. Unlike the Majority Leader, the Minority Leader is on the ballot for Speaker of the House during the convening of the Congress. If the
Minority Leader's party takes control of the House, and the party officers are all re-elected to their seats, the Minority Leader is usually the party's top
choice for Speaker for the next Congress, while the Minority Whip is typically in line to become Majority Leader. The Minority Leader usually meets with the
Majority Leader and the Speaker to discuss agreements on controversial issues.
</item 7>

<item 8>
110th United States Congress
The Democratic Party controlled a majority in both chambers for the first time since the end of the 103rd Congress in 1995. Although the Democrats held fewer
than 50 Senate seats, they had an operational majority because the two independent senators caucused with the Democrats for organizational purposes. No
Democratic - held seats had fallen to the Republican Party in the 2006 elections. Democrat Nancy Pelosi became the first woman Speaker of the House. The House
also received the first Muslim (Keith Ellison) and Buddhist (Hank Johnson and Mazie Hirono) members of Congress.
</item 8>

<item 9>
Party leaders of the United States Senate
The Senate is currently composed of 51 Republicans, 47 Democrats, and 2 independents, both of whom caucus with the Democrats.
</item 9>

<item 10>
Party leaders of the United States Senate
The Senate Majority and Minority Leaders are two United States Senators and members of the party leadership of the United States Senate. These leaders serve as
the chief Senate spokespeople for the political parties respectively holding the majority and the minority in the United States Senate, and manage and schedule
the legislative and executive business of the Senate. They are elected to their positions in the Senate by their respective party caucuses, the Senate
Democratic Caucus and the Senate Republican Conference.
</item 10>

<item 11>
Party leaders of the United States House of Representatives
In addition, the minority leader has a number of other institutional functions. For instance, the minority leader is sometimes statutorily authorized to appoint
individuals to certain federal entities; he or she and the majority leader each name three Members to serve as Private Calendar objectors; he or she is
consulted with respect to reconvening the House per the usual formulation of conditional concurrent adjournment resolutions; he or she is a traditional member
of the House Office Building Commission; he or she is a member of the United States Capitol Preservation Commission; and he or she may, after consultation with
the Speaker, convene an early organizational party caucus or conference. Informally, the minority leader maintains ties with majority party leaders to learn
about the schedule and other House matters and forges agreements or understandings with them insofar as feasible.
</item 11>

<item 12>
Majority leader
In the United States House of Representatives, the majority leader is elected by U.S. Congressmen in the political party holding the largest number of seats in
the House. While the responsibilities vary depending upon the political climate, the Majority Leader of the United States House of Representatives typically
sets the floor agenda and oversees the committee chairmen.
</item 12>

<item 13>
44th United States Congress
The Forty-fourth United States Congress was a meeting of the legislative branch of the United States federal government, consisting of the United States Senate
and the United States House of Representatives. It met in Washington, D.C. from March 4, 1875, to March 4, 1877, during the seventh and eighth years of Ulysses
S. Grant's presidency. The apportionment of seats in the House of Representatives was based on the Ninth Census of the United States in 1870. For the first time
since the American Civil War, the House had a Democratic majority. The Senate maintained a Republican majority.
</item 13>

<item 14>
Political party
with power split between Democrats and Republicans. Still coalition governments struggle, sometimes for years, to change policy and often fail altogether, post
World War II France and Italy being prime examples. When one party in a two-party system controls all elective branches, however, policy changes can be both
swift and significant. Democrats Woodrow Wilson, Franklin Roosevelt and Lyndon Johnson were beneficiaries of such fortuitous circumstances, as were Republicans
as far removed in time as Abraham Lincoln and Ronald Reagan. Barack Obama briefly had such an advantage between 2009 and 2011.
</item 14>

<item 15>
Dwight D. Eisenhower
The Democrats gained a majority in both houses in the 1954 election. Eisenhower had to work with the Democratic Majority Leader Lyndon B. Johnson (later U.S.
president) in the Senate and Speaker Sam Rayburn in the House, both from Texas. Joe Martin, the Republican Speaker from 1947 to 1949 and again from 1953 to
1955, wrote that Eisenhower "never surrounded himself with assistants who could solve political problems with professional skill. There were exceptions, Leonard
W. Hall, for example, who as chairman of the Republican National Committee tried to open the administration's eyes to the political facts of life, with
occasional success. However, these exceptions were not enough to right the balance."
</item 15>

<item 16>
Dwight D. Eisenhower
As the 1954 congressional elections approached, and it became evident that the Republicans were in danger of losing their thin majority in both houses,
Eisenhower was among those blaming the Old Guard for the losses, and took up the charge to stop suspected efforts by the right wing to take control of the GOP.
Eisenhower then articulated his position as a moderate, progressive Republican: "I have just one purpose ... and that is to build up a strong progressive
Republican Party in this country. If the right wing wants a fight, they are going to get it ... before I end up, either this Republican Party will reflect
progressivism or I won't be with them anymore."
</item 16>

<item 17>
Party leaders of the United States House of Representatives
In 1998, with Speaker Newt Gingrich announcing his resignation, both Majority Leader Dick Armey and Majority Whip Tom DeLay did not contest the Speakership
which eventually went to Chief Deputy Whip Dennis Hastert.
</item 17>

<item 18>
2002 United States House of Representatives elections
The Elections for the United States House of Representatives on 5 November 2002 was in the middle of President George W. Bush's first term. Although it was a
midterm election, the Republican Party gained a net eight seats, solidifying their majority. Together with gains made in the Senate, it was one of the few
mid-term elections that the party in control of the White House increased their number of seats in the House (the other such mid-term elections were in 1934 and
1998).
</item 18>

<item 19>
United States House of Representatives
The presiding officer is the Speaker of the House, who is elected by the members thereof and is therefore traditionally the leader of the controlling party. He
or she and other floor leaders are chosen by the Democratic Caucus or the Republican Conference, depending on whichever party has more voting members. The House
meets in the south wing of the United States Capitol.
</item 19>

<item 20>
2010 United States House of Representatives elections
Republicans regained control of the chamber they had lost in the 2006 midterm elections, picking up a net total of 63 seats and erasing the gains Democrats made
in 2006 and 2008. Although the sitting U.S. President's party usually loses seats in a midterm election, the 2010 election resulted in the highest loss of a
party in a House midterm election since 1938, and the largest House swing since 1948. This also happened to be the Republicans' largest gain in House seats
since 1938. Republicans gained the most in New York state where they picked up six seats, defeating five incumbents and winning an open Democratic district. The
heavy Democratic Party losses were attributed to anger with President Obama, opposition to the Affordable Care Act, large budget deficits and the weak economy.
This was also the third consecutive midterm election in a president's first term where the Republican Party has made gains in the House of Representatives, as
well as the second consecutive midterm election where party control of the said chamber changed hands.
</item 20>
=== END ITEM id=b36b5191269da0ae ===
