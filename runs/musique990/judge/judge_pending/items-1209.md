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

This file has 1 items.

=== ITEM id=da8b06c81333f05d ===
Gold sentences and facts:
Sentence 0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 0.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 0.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 0.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 0.3: The Kingdom of Saudi Arabia lies north of Yemen.
  Fact 0.4: Saudi Arabia's extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 0.5: Saudi Arabia occupies 80% of the Arabian Peninsula.
  Fact 0.6: Most of Saudi Arabia's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 0.7: The Republic of Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 0.8: Because Saudi Arabia's boundaries are undefined, the exact size of the country remains unknown.
  Fact 0.9: The Saudi government estimates the country at 2,217,949 square kilometres.
  Fact 0.10: Other reputable estimates of Saudi Arabia's size vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 0.11: Less than 1% of Saudi Arabia's total area is suitable for cultivation.
  Fact 0.12: In the early 1990s, population distribution in Saudi Arabia varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
Sentence 1: For much of the region's history a patchwork of tribal rulers controlled most of the area. The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia. From the mid-18th century, imbued with the religious zeal of the Wahhabi Islamic movement, they became aggressively expansionist. Over the following 150 years, the extent of the Al Saud territory fluctuated. However, between 1902 and 1927, the Al Saud leader, Abdulaziz, carried out a series of wars of conquest which resulted in his establishing the Kingdom of Saudi Arabia in 1930.
  Fact 1.0: For much of the region's history, a patchwork of tribal rulers controlled most of the area.
  Fact 1.1: The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia.
  Fact 1.2: From the mid-18th century, the Al Saud, imbued with the religious zeal of the Wahhabi Islamic movement, became aggressively expansionist.
  Fact 1.3: Over the following 150 years, the extent of Al Saud territory fluctuated.
  Fact 1.4: Between 1902 and 1927, Al Saud leader Abdulaziz carried out a series of wars of conquest.
  Fact 1.5: Abdulaziz's wars of conquest resulted in his establishing the Kingdom of Saudi Arabia in 1930.
Sentence 2: Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل ‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally. The population of Israel was estimated in 2017 to be 8,777,580 people, of whom 74.7% were Jewish, 20.8% Arab and 4.5% others.
  Fact 2.0: Israel, officially the State of Israel, is a country in the Middle East.
  Fact 2.1: Israel is called יִשְׂרָאֵל in Hebrew and إِسْرَائِيل in Arabic.
  Fact 2.2: Israel is on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea.
  Fact 2.3: Israel has a land border with Lebanon to the north.
  Fact 2.4: Israel has a land border with Syria to the northeast.
  Fact 2.5: Israel has a land border with Jordan on the east.
  Fact 2.6: Israel borders the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively.
  Fact 2.7: Israel borders Egypt to the southwest.
  Fact 2.8: Israel contains geographically diverse features within its relatively small area.
  Fact 2.9: Israel's economy and technology center is Tel Aviv.
  Fact 2.10: Israel's seat of government and proclaimed capital is Jerusalem.
  Fact 2.11: The state's sovereignty over East Jerusalem is not recognised internationally.
  Fact 2.12: Israel's population was estimated in 2017 to be 8,777,580 people.
  Fact 2.13: In 2017, 74.7% of Israel's population was Jewish, 20.8% Arab and 4.5% others.
Sentence 3: Shiraz is the economic center of southern Iran. The second half of the 19th century witnessed certain economic developments that greatly changed the economy of Shiraz. The opening of the Suez Canal in 1869 allowed the extensive import into southern Iran of inexpensive European factory-made goods, either directly from Europe or via India. Farmers in unprecedented numbers began planting cash crops such as opium poppy, tobacco, and cotton. Many of these export crops passed through Shiraz on their way to the Persian Gulf. Iranian long-distance merchants from Fars developed marketing networks for these commodities, establishing trading houses in Bombay, Calcutta, Port Said, Istanbul and even Hong Kong.Shiraz's economic base is in its provincial products, which include grapes, citrus fruits, cotton and rice. Industries such as cement production, sugar, fertilizers, textile products, wood products, metalwork and rugs dominate. Shirāz also has a major oil refinery and is also a major center for Iran's electronic industries. 53% of Iran's electronic investment has been centered in Shiraz.
  Fact 3.0: Shiraz is the economic center of southern Iran.
  Fact 3.1: The second half of the 19th century witnessed certain economic developments that greatly changed the economy of Shiraz.
  Fact 3.2: The opening of the Suez Canal in 1869 allowed the extensive import into southern Iran of inexpensive European factory-made goods, either directly from Europe or via India.
  Fact 3.3: Farmers in unprecedented numbers began planting cash crops such as opium poppy, tobacco, and cotton.
  Fact 3.4: Many of these export crops passed through Shiraz on their way to the Persian Gulf.
  Fact 3.5: Iranian long-distance merchants from Fars developed marketing networks for these commodities.
  Fact 3.6: Iranian long-distance merchants from Fars established trading houses in Bombay, Calcutta, Port Said, Istanbul and even Hong Kong.
  Fact 3.7: Shiraz's economic base is in its provincial products, which include grapes, citrus fruits, cotton and rice.
  Fact 3.8: Industries such as cement production, sugar, fertilizers, textile products, wood products, metalwork and rugs dominate in Shiraz.
  Fact 3.9: Shiraz has a major oil refinery.
  Fact 3.10: Shiraz is a major center for Iran's electronic industries.
  Fact 3.11: 53% of Iran's electronic investment has been centered in Shiraz.

Retrieved items:
<item 1>
Tzelafon
Tzelafon () is a moshav in central Israel. Located to the north of Beit Shemesh, it falls under the jurisdiction of Mateh Yehuda Regional Council. In it had a
population of .
</item 1>

<item 2>
Day's journey
In the Bible, it is not as precisely defined as other Biblical measurements of distance; the distance has been estimated from 32 to 40 kilometers (20 -- 25
miles).
</item 2>

<item 3>
Olive
Olives are not native to the Americas. Spanish colonists brought the olive to the New World, where its cultivation prospered in present - day Peru and Chile.
The first seedlings from Spain were planted in Lima by Antonio de Rivera in 1560. Olive tree cultivation quickly spread along the valleys of South America's dry
Pacific coast where the climate was similar to the Mediterranean. Spanish missionaries established the tree in the 18th century in California. It was first
cultivated at Mission San Diego de Alcalá in 1769 or later around 1795. Orchards were started at other missions, but in 1838, an inspection found only two olive
orchards in California. Cultivation for oil gradually became a highly successful commercial venture from the 1860s onward. In Japan, the first successful
planting of olive trees happened in 1908 on Shodo Island, which became the cradle of olive cultivation. An estimated 865 million olive trees are in the world
today (as of 2005), and the vast majority of these are found in Mediterranean countries, with traditionally marginal areas accounting for no more than 25% of
olive - planted area and 10% of oil production.
</item 3>

<item 4>
Opening of the North Atlantic Ocean
Rocks from the North Atlantic Igneous Province have been found in Greenland, the Irminger Basin, Faroe Islands, Vøring Plateau (off Norway), Faroe - Shetland
Basin, Hebrides, Outer Moray Firth and Denmark. The supercontinent known as Pangea existed during the late Paleozoic and early Mesozoic eras and began to rift
around 200 million years ago. Pangea had three major phases of breakup. The first major phase began in the Early - Middle Jurassic, taking place between North
America and Africa. The second major phase of breakup began in the Early Cretaceous. The South Atlantic Ocean opened around 140 million years ago as Africa
separated from South America, and about the same time, India separated from Antarctica and Australia, forming the central Indian Ocean. The final major phase of
breakup occurred in the early Cenozoic, as Laurentia separated from Eurasia. As the two plates broke free from each other, the Atlantic Ocean continued to
expand.
</item 4>

<item 5>
Berhale (woreda)
Berahle is one of the woredas in the Afar Region of Ethiopia. Part of the Administrative Zone 2, Berahle's territory includes part of the Afar Depression. This
woreda is bordered on the south by Afdera and Abala, on the southwest by the Tigray Region, on the west by Koneba, on the north by Dallol, and on the northeast
by Eritrea. Towns in Berahle include Berhale and Tiyarabora.
</item 5>

<item 6>
Egypt
Egypt also hosts an unknown number of refugees and asylum seekers, estimated to be between 500,000 and 3 million. There are some 70,000 Palestinian refugees,
and about 150,000 recently arrived Iraqi refugees, but the number of the largest group, the Sudanese, is contested.[nb 1] The once-vibrant and ancient Greek and
Jewish communities in Egypt have almost disappeared, with only a small number remaining in the country, but many Egyptian Jews visit on religious or other
occasions and tourism. Several important Jewish archaeological and historical sites are found in Cairo, Alexandria and other cities.
</item 6>

<item 7>
Iron Dome
Iron Dome (, "") is a mobile all-weather air defense system developed by Rafael Advanced Defense Systems and Israel Aerospace Industries. The system is designed
to intercept and destroy short-range rockets and artillery shells fired from distances of to away and whose trajectory would take them to an Israeli populated
area. Israel hopes to increase the range of Iron Dome's interceptions, from the current maximum of to and make it more versatile so that it could intercept
rockets coming from two directions simultaneously.
</item 7>

<item 8>
Greece
Phytogeographically, Greece belongs to the Boreal Kingdom and is shared between the East Mediterranean province of the Mediterranean Region and the Illyrian
province of the Circumboreal Region. According to the World Wide Fund for Nature and the European Environment Agency, the territory of Greece can be subdivided
into six ecoregions: the Illyrian deciduous forests, Pindus Mountains mixed forests, Balkan mixed forests, Rhodope montane mixed forests, Aegean and Western
Turkey sclerophyllous and mixed forests and Crete Mediterranean forests.
</item 8>

<item 9>
Ngunguru River
The Ngunguru River is a river of the Northland Region of New Zealand's North Island. It initially flows southwest before turning east to flow into a long, wide
estuary which empties into Ngunguru Bay to the northwest of Whangarei. The town of Ngunguru sits on the estuary's north bank at its opening to the bay.
</item 9>

<item 10>
Near East
One such institution is the Centre for the Study of Ancient Documents (CSAD) founded by and located centrally at Oxford University, Great Britain. Among its
many activities CSAD numbers "a long-term project to create a library of digitised images of Greek inscriptions." These it arranges by region. The Egypt and the
Near East region besides Egypt includes Cyprus, Persia and Afghanistan but not Asia Minor (a separate region).
</item 10>

<item 11>
Hevel Eilot Regional Council
Hevel Eilot Regional Council (, "Mo'atza Azorit Hevel Eilot") is a regional council in the Southern District of Israel, near the city of Eilat. It is the
southernmost regional council in Israel.
</item 11>

<item 12>
Ashkenazi Jews
A 2010 study by Bray et al., using SNP microarray techniques and linkage analysis found that when assuming Druze and Palestinian Arab populations to represent
the reference to world Jewry ancestor genome, between 35 to 55 percent of the modern Ashkenazi genome can possibly be of European origin, and that European
"admixture is considerably higher than previous estimates by studies that used the Y chromosome" with this reference point. Assuming this reference point the
linkage disequilibrium in the Ashkenazi Jewish population was interpreted as "matches signs of interbreeding or 'admixture' between Middle Eastern and European
populations". On the Bray et al. tree, Ashkenazi Jews were found to be a genetically more divergent population than Russians, Orcadians, French, Basques,
Italians, Sardinians and Tuscans. The study also observed that Ashkenazim are more diverse than their Middle Eastern relatives, which was counterintuitive
because Ashkenazim are supposed to be a subset, not a superset, of their assumed geographical source population. Bray et al.
</item 12>

<item 13>
Star of David
The flag of Israel, depicting a blue Star of David on a white background, between two horizontal blue stripes was adopted on October 28, 1948, five months after
the country's establishment. The origins of the flag's design date from the First Zionist Congress in 1897; the flag has subsequently been known as the ``flag
of Zion ''.
</item 13>

<item 14>
British Empire
The British Mandate of Palestine, where an Arab majority lived alongside a Jewish minority, presented the British with a similar problem to that of India. The
matter was complicated by large numbers of Jewish refugees seeking to be admitted to Palestine following the Holocaust, while Arabs were opposed to the creation
of a Jewish state. Frustrated by the intractability of the problem, attacks by Jewish paramilitary organisations and the increasing cost of maintaining its
military presence, Britain announced in 1947 that it would withdraw in 1948 and leave the matter to the United Nations to solve. The UN General Assembly
subsequently voted for a plan to partition Palestine into a Jewish and an Arab state.
</item 14>

<item 15>
Israel
After World War II, Britain found itself in intense conflict with the Jewish community over Jewish immigration limits, as well as continued conflict with the
Arab community over limit levels. The Haganah joined Irgun and Lehi in an armed struggle against British rule. At the same time, hundreds of thousands of Jewish
Holocaust survivors and refugees sought a new life far from their destroyed communities in Europe. The Yishuv attempted to bring these refugees to Palestine but
many were turned away or rounded up and placed in detention camps in Atlit and Cyprus by the British. Escalating violence culminated with the 1946 King David
Hotel bombing which Bruce Hoffman characterized as one of the "most lethal terrorist incidents of the twentieth century". In 1947, the British government
announced it would withdraw from Mandatory Palestine, stating it was unable to arrive at a solution acceptable to both Arabs and Jews.
</item 15>

<item 16>
Cotton
Cotton remains a major export of the southern United States, and a majority of the world's annual cotton crop is of the long - staple American variety.
</item 16>

<item 17>
National parks and nature reserves of Israel
National parks of Israel are declared historic sites or nature reserves, which are mostly operated and maintained by the National Nature and Parks Authority. As
of 2015, Israel maintains more than 400 nature reserves that protect 2,500 species of indigenous wild plants, 20 species of fish, 400 species of birds and 70
species of mammals.
</item 17>

<item 18>
Ashkenazi Jews
The genome-wide genetic study carried out in 2010 by Behar et al. examined the genetic relationships among all major Jewish groups, including Ashkenazim, as
well as the genetic relationship between these Jewish groups and non-Jewish ethnic populations. The study found that contemporary Jews (excluding Indian and
Ethiopian Jews) have a close genetic relationship with people from the Levant. The authors explained that "the most parsimonious explanation for these
observations is a common genetic origin, which is consistent with an historical formulation of the Jewish people as descending from ancient Hebrew and Israelite
residents of the Levant".
</item 18>

<item 19>
Geography of Iran
Geographically, Iran is located in West Asia and borders the Caspian Sea, Persian Gulf, and Gulf of Oman. Its mountains have helped to shape both the political
and the economic history of the country for several centuries. The mountains enclose several broad basins, on which major agricultural and urban settlements are
located. Until the 20th century, when major highways and railroads were constructed through the mountains to connect the population centers, these basins tended
to be relatively isolated from one another.
</item 19>

<item 20>
Gamal Abdel Nasser
Simultaneous with Israel's February raid, the Baghdad Pact was formed between some regional allies of the UK. Nasser considered the Baghdad Pact a threat to his
efforts to eliminate British military influence in the Middle East, and a mechanism to undermine the Arab League and "perpetuate [Arab] subservience to Zionism
and [Western] imperialism". Nasser felt that if he was to maintain Egypt's regional leadership position he needed to acquire modern weaponry to arm his
military. When it became apparent to him that Western countries would not supply Egypt under acceptable financial and military terms, Nasser turned to the
Eastern Bloc and concluded a US$320,000,000 armaments agreement with Czechoslovakia on 27 September. Through the Czechoslovakian arms deal, the balance of power
between Egypt and Israel was more or less equalized and Nasser's role as the Arab leader defying the West was enhanced.
</item 20>

<item 21>
Israel
Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل
‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon
to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and
Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel
Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally.
</item 21>

<item 22>
Oxyrhynchus
For more than 1000 years, the inhabitants of Bahnasa dumped garbage at a series of sites out in the desert sands beyond the town limits. The fact that the town
was built on a canal rather than on the Nile itself was important, because this meant that the area did not flood every year with the rising of the river, as
did the districts along the riverbank. When the canals dried up, the water table fell and never rose again. The area west of the Nile has virtually no rain, so
the garbage dumps of Oxyrhynchus were gradually covered with sand and were forgotten for another 1000 years.
</item 22>

<item 23>
Ancient Egyptian agriculture
The civilization of Ancient Egypt was indebted to the Nile River and its dependable seasonal flooding. The river's predictability and the fertile soil allowed
the Egyptians to build an empire on the basis of great agricultural wealth. Egyptians are credited as being one of the first groups of people to practice
agriculture on a large scale. This was possible because of the ingenuity of the Egyptians as they developed basin irrigation. Their farming practices allowed
them to grow staple food crops, especially grains such as wheat and barley, and industrial crops, such as flax and papyrus.
</item 23>

<item 24>
R359 (South Africa)
The R359 is a regional route in the Northern Cape province of South Africa that runs along the south bank of the Orange River from Augrabies Falls through
Augrabies and Kakamas to Upington.
</item 24>

<item 25>
Ashkenazi Jews
The origins of the Ashkenazim are obscure, and many theories have arisen speculating about their ultimate provenance. The most well supported theory is the one
that details a Jewish migration through what is now Italy and other parts of southern Europe. The historical record attests to Jewish communities in southern
Europe since pre-Christian times. Many Jews were denied full Roman citizenship until 212 CE, when Emperor Caracalla granted all free peoples this privilege.
Jews were required to pay a poll tax until the reign of Emperor Julian in 363. In the late Roman Empire, Jews were free to form networks of cultural and
religious ties and enter into various local occupations. But, after Christianity became the official religion of Rome and Constantinople in 380, Jews were
increasingly marginalized.
</item 25>

<item 26>
Eritrea
Eritrea (/ ˌɛrɪˈtreɪ. ə / or / ˌɛrɪˈtriːə /; Tigrinya: ኤርትራ, listen (help info)), officially the State of Eritrea, is a country in the Horn of Africa, with its
capital at Asmara. It is bordered by Sudan in the west, Ethiopia in the south, and Djibouti in the southeast. The northeastern and eastern parts of Eritrea have
an extensive coastline along the Red Sea. The nation has a total area of approximately 117,600 km (45,406 sq mi), and includes the Dahlak Archipelago and
several of the Hanish Islands. Its toponym Eritrea is based on the Greek name for the Red Sea (Ἐρυθρὰ Θάλασσα Erythra Thalassa), which was first adopted for
Italian Eritrea in 1890.
</item 26>

<item 27>
Shiraz
Shiraz is the economic center of southern Iran. The second half of the 19th century witnessed certain economic developments that greatly changed the economy of
Shiraz. The opening of the Suez Canal in 1869 allowed the extensive import into southern Iran of inexpensive European factory-made goods, either directly from
Europe or via India. Farmers in unprecedented numbers began planting cash crops such as opium poppy, tobacco, and cotton. Many of these export crops passed
through Shiraz on their way to the Persian Gulf. Iranian long-distance merchants from Fars developed marketing networks for these commodities, establishing
trading houses in Bombay, Calcutta, Port Said, Istanbul and even Hong Kong.Shiraz's economic base is in its provincial products, which include grapes, citrus
fruits, cotton and rice. Industries such as cement production, sugar, fertilizers, textile products, wood products, metalwork and rugs dominate. Shirāz also has
a major oil refinery and is also a major center for Iran's electronic industries. 53% of Iran's electronic investment has been centered in Shiraz.
</item 27>

<item 28>
Ami'oz
Ami'oz () is a moshav in southern Israel. Located in the Hevel Eshkol area of the north-western Negev desert near the border with the Gaza Strip, it falls under
the jurisdiction of Eshkol Regional Council. In it had a population of .
</item 28>

<item 29>
Ashkenazi Jews
A 2010 study on Jewish ancestry by Atzmon-Ostrer et al. stated "Two major groups were identified by principal component, phylogenetic, and identity by descent
(IBD) analysis: Middle Eastern Jews and European/Syrian Jews. The IBD segment sharing and the proximity of European Jews to each other and to southern European
populations suggested similar origins for European Jewry and refuted large-scale genetic contributions of Central and Eastern European and Slavic populations to
the formation of Ashkenazi Jewry", as both groups – the Middle Eastern Jews and European/Syrian Jews – shared common ancestors in the Middle East about 2500
years ago. The study examines genetic markers spread across the entire genome and shows that the Jewish groups (Ashkenazi and non Ashkenazi) share large swaths
of DNA, indicating close relationships and that each of the Jewish groups in the study (Iranian, Iraqi, Syrian, Italian, Turkish, Greek and Ashkenazi) has its
own genetic signature but is more closely related to the other Jewish groups than to their fellow non-Jewish countrymen.
</item 29>

<item 30>
East Prussia
After the expulsion of the German population ethnic Russians, Belarusians, and Ukrainians were settled in the northern part. In the Soviet part of the region, a
policy of eliminating all remnants of German history was pursued. All German place names were replaced by new Russian names. The exclave was a military zone,
which was closed to foreigners; Soviet citizens could only enter with special permission. In 1967 the remnants of Königsberg Castle were demolished on the
orders of Leonid Brezhnev to make way for a new "House of the Soviets".
</item 30>

<item 31>
Jews
Subsequent studies carried out by Feder et al. confirmed the large portion of non-local maternal origin among Ashkenazi Jews. Reflecting on their findings
related to the maternal origin of Ashkenazi Jews, the authors conclude "Clearly, the differences between Jews and non-Jews are far larger than those observed
among the Jewish communities. Hence, differences between the Jewish communities can be overlooked when non-Jews are included in the comparisons."
</item 31>

<item 32>
Apulia
It is bordered by the other Italian regions of Molise to the north, Campania to the west, and Basilicata to the southwest. Across the Adriatic and Ionian Seas,
it faces Albania, Bosnia-Herzegovina, Croatia, Greece, and Montenegro. Its capital city is Bari.
</item 32>

<item 33>
Near East
Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the
discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
</item 33>

<item 34>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 34>

<item 35>
Western Region (Ghana)
The Western Region is located in south Ghana, spreads from the Ivory Coast border in the west to the Central region in the east, includes the capital and large
twin city of Sekondi - Takoradi on the coast, coastal Axim, and a hilly inland area including Elubo. It includes Ghana's southernmost location, Cape Three
Points, where crude oil was discovered in commercial quantities in June 2007. The Western Region enjoys a long coastline that stretches from South Ghana's
border with Ivory Coast to the Western region's boundary with the Central Region on the east.
</item 35>

<item 36>
Israel
Israel is served by two international airports, Ben Gurion International Airport, the country's main hub for international air travel near Tel Aviv-Yafo, Ovda
Airport in the south, as well as several small domestic airports. Ben Gurion, Israel's largest airport, handled over 12.1 million passengers in 2010. On the
Mediterranean coast, Haifa Port is the country's oldest and largest port, while Ashdod Port is one of the few deep water ports in the world built on the open
sea. In addition to these, the smaller Port of Eilat is situated on the Red Sea, and is used mainly for trading with Far East countries.
</item 36>

<item 37>
Egypt
With over 90 million inhabitants, Egypt is the most populous country in North Africa and the Arab World, the third-most populous in Africa (after Nigeria and
Ethiopia), and the fifteenth-most populous in the world. The great majority of its people live near the banks of the Nile River, an area of about 40,000 square
kilometres (15,000 sq mi), where the only arable land is found. The large regions of the Sahara desert, which constitute most of Egypt's territory, are sparsely
inhabited. About half of Egypt's residents live in urban areas, with most spread across the densely populated centres of greater Cairo, Alexandria and other
major cities in the Nile Delta.
</item 37>

<item 38>
1973 oil crisis
In response to American aid to Israel, on October 16, 1973, OPEC raised the posted price of oil by 70%, to $5.11 a barrel. The following day, oil ministers
agreed to the embargo, a cut in production by five percent from September's output and to continue to cut production in five percent monthly increments until
their economic and political objectives were met. On October 19, Nixon requested Congress to appropriate $2.2 billion in emergency aid to Israel, including $1.5
billion in outright grants. George Lenczowski notes, "Military supplies did not exhaust Nixon's eagerness to prevent Israel's collapse...This [$2.2 billion]
decision triggered a collective OPEC response." Libya immediately announced it would embargo oil shipments to the United States. Saudi Arabia and the other Arab
oil-producing states joined the embargo on October 20, 1973. At their Kuwait meeting, OAPEC proclaimed the embargo that curbed exports to various countries and
blocked all oil deliveries to the US as a "principal hostile country".
</item 38>

<item 39>
Cotton
Successful cultivation of cotton requires a long frost-free period, plenty of sunshine, and a moderate rainfall, usually from 600 to 1,200 mm (24 to 47 in).
Soils usually need to be fairly heavy, although the level of nutrients does not need to be exceptional. In general, these conditions are met within the
seasonally dry tropics and subtropics in the Northern and Southern hemispheres, but a large proportion of the cotton grown today is cultivated in areas with
less rainfall that obtain the water from irrigation. Production of the crop for a given year usually starts soon after harvesting the preceding autumn. Cotton
is naturally a perennial but is grown as an annual to help control pests. Planting time in spring in the Northern hemisphere varies from the beginning of
February to the beginning of June. The area of the United States known as the South Plains is the largest contiguous cotton-growing region in the world. While
dryland (non-irrigated) cotton is successfully grown in this region, consistent yields are only produced with heavy reliance on irrigation water drawn from the
Ogallala Aquifer.
</item 39>

<item 40>
Ashkenazi Jews
Before 2006, geneticists had largely attributed the ethnogenesis of most of the world's Jewish populations, including Ashkenazi Jews, to Israelite Jewish male
migrants from the Middle East and "the women from each local population whom they took as wives and converted to Judaism." Thus, in 2002, in line with this
model of origin, David Goldstein, now of Duke University, reported that unlike male Ashkenazi lineages, the female lineages in Ashkenazi Jewish communities "did
not seem to be Middle Eastern", and that each community had its own genetic pattern and even that "in some cases the mitochondrial DNA was closely related to
that of the host community." In his view this suggested "that Jewish men had arrived from the Middle East, taken wives from the host population and converted
them to Judaism, after which there was no further intermarriage with non-Jews."
</item 40>

<item 41>
Israel
The population of Israel was estimated in 2017 to be 8,777,580 people, of whom 74.7% were Jewish, 20.8% Arab and 4.5% others.
</item 41>

<item 42>
Cotton
Since cotton is somewhat salt and drought tolerant, this makes it an attractive crop for arid and semiarid regions. As water resources get tighter around the
world, economies that rely on it face difficulties and conflict, as well as potential environmental problems. For example, improper cropping and irrigation
practices have led to desertification in areas of Uzbekistan, where cotton is a major export. In the days of the Soviet Union, the Aral Sea was tapped for
agricultural irrigation, largely of cotton, and now salination is widespread.
</item 42>

<item 43>
East Jersey
The Province of East Jersey, along with the Province of West Jersey, between 1674 and 1702 in accordance with the Quintipartite Deed were two distinct political
divisions of the Province of New Jersey, which became the U.S. state of New Jersey. The two provinces were amalgamated in 1702. East Jersey's capital was
located at Perth Amboy. Determination of an exact location for a border between West Jersey and East Jersey was often a matter of dispute.
</item 43>

<item 44>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 44>

<item 45>
Route 888 (Israel)
Route 888 is a north-south regional highway in northern Israel. It begins at Beit Tzida junction with Highway 87 and ends at Beit HaMekhes junction with Highway
91.
</item 45>

<item 46>
Palestinian territories
Palestinian territories and occupied Palestinian territories (OPT or oPt) are terms often used to describe the West Bank (including East Jerusalem) and the Gaza
Strip, which are occupied or otherwise under the control of Israel. Israeli governments have maintained that the area involved is within territorial dispute.
The extent of the territories, while subject to future negotiations, have frequently been defined by the Green Line.
</item 46>

<item 47>
Arabian Peninsula
Before the modern era, it was divided into four distinct regions: Hejaz (Tihamah), Najd (Al - Yamama), Southern Arabia (Hadhramaut) and Eastern Arabia. Hejaz
and Najd make up most of Saudi Arabia. Southern Arabia consists of Yemen and some parts of Saudi Arabia (Najran, Jizan, Asir) and Oman (Dhofar). Eastern Arabia
consists of the entire coastal strip of the Persian Gulf.
</item 47>

<item 48>
Banana production in the United States
The first commercial banana farm in the United States was established in Florida, near Silver Lake, in 1876. A number of independent banana farms and cultivars
have been located in a number of areas, reaching as far north as the southern Midwest and Ohio river, where wild banana trees can be found along the banks of
the Ohio at far southern Illinois, Indiana, and Missouri, just north of Kentucky. This region equates roughly with the northernmost terminus of the subtropical
crop - growing region of the US, which ends at about Cincinnati, Ohio, and further east in cities and locations such as Philadelphia, Pennsylvania, New York
City and Long Island in New York, and coastal regions of southern New England. Banana growth further west along this ecological transition line, such as in
central to northern Missouri and northern Kansas / far southern Nebraska is highly dubious and uncertain, due to extreme temperature fluctuations and an
increase in aridity.
</item 48>

<item 49>
Israel
Israel has two official languages, Hebrew and Arabic. Hebrew is the primary language of the state and is spoken everyday by the majority of the population, and
Arabic is spoken by the Arab minority and Hebrew is taught in Arab schools. English was an official language during the Mandate period; it lost this status
after the creation of Israel, but retains a role comparable to that of an official language, as may be seen in road signs and official documents. Many Israelis
communicate reasonably well in English, as many television programs are broadcast in English with subtitles and the language is taught from the early grades in
elementary school. In addition, Israeli universities offer courses in the English language on various subjects. As a country of immigrants, many languages can
be heard on the streets. Due to mass immigration from the former Soviet Union and Ethiopia (some 130,000 Ethiopian Jews live in Israel), Russian and Amharic are
widely spoken. More than one million Russian-speaking immigrants arrived in Israel from the former Soviet Union states between 1990 and 2004. French is spoken
by around 700,000 Israelis, mostly originating from France and North Africa (see Maghrebi Jews).
</item 49>

<item 50>
Dila, Ethiopia
Dilla () is a market town and separate woreda in southern Ethiopia. The administrative center of the Gedeo Zone in the Southern Nations, Nationalities, and
Peoples Region (SNNPR), it is located on the main road from Addis Ababa to Nairobi. The town has a longitude and latitude of , with an elevation of 1570 meters
above sea level. It was part of Wenago woreda and is currently surrounded by Dila Zuria woreda.
</item 50>

<item 51>
Hellenistic period
Between 301 and 219 BCE the Ptolemies ruled Judea in relative peace, and Jews often found themselves working in the Ptolemaic administration and army, which led
to the rise of a Hellenized Jewish elite class (e.g. the Tobiads). The wars of Antiochus III brought the region into the Seleucid empire; Jerusalem fell to his
control in 198 and the Temple was repaired and provided with money and tribute. Antiochus IV Epiphanes sacked Jerusalem and looted the Temple in 169 BCE after
disturbances in Judea during his abortive invasion of Egypt. Antiochus then banned key Jewish religious rites and traditions in Judea. He may have been
attempting to Hellenize the region and unify his empire and the Jewish resistance to this eventually led to an escalation of violence. Whatever the case,
tensions between pro and anti-Seleucid Jewish factions led to the 174–135 BCE Maccabean Revolt of Judas Maccabeus (whose victory is celebrated in the Jewish
festival of Hanukkah).
</item 51>

<item 52>
United Nations General Assembly resolution ES-10/L.22
On 6 December 2017, US President Donald Trump said that he would recognise Jerusalem as Israel's capital and begin the process of moving the embassy from Tel
Aviv to Jerusalem. This was a departure from previous Security Council resolutions and prevailing international norms (where no state either recognises
Jerusalem as a national capital nor has an embassy there).
</item 52>

<item 53>
Revival of the Hebrew language
The revival of the Hebrew language took place in Europe and Israel toward the end of the 19th century and into the 20th century, through which the language's
usage changed from the sacred language of Judaism to a spoken and written language used for daily life in Israel. The process began as Jews started arriving in
Palestine in the first half of the nineteenth century and used Hebrew as a lingua franca. However, a parallel development in Europe changed Hebrew from
primarily a sacred liturgical language into a literary language which played a key role in the development of nationalist educational programs. Modern Hebrew,
along with Modern Arabic, has been an official language in Israel since the British Mandate of Palestine, a situation that continued after the Israeli
Declaration of Independence in 1948. More than purely a linguistic process, the revival of Hebrew was utilized by Jewish modernization and political movements,
and became a tenet of the ideology associated with settlement of the land, Zionism and Israeli policy.
</item 53>

<item 54>
Nile
It flows north through Tanzania, Lake Victoria, Uganda and South Sudan.  The Blue Nile begins at Lake Tana in Ethiopia and flows into Sudan from the southeast.
The two rivers meet just north of the Sudanese capital of Khartoum.The northern section of the river flows north almost entirely through the Sudanese desert to
Egypt, then ends in a large delta and flows into the Mediterranean Sea. Egyptian civilization and Sudanese kingdoms have depended on the river since ancient
times. Most of the population and cities of Egypt lie along those parts of the Nile valley north of Aswan, and nearly all the cultural and historical sites of
Ancient Egypt are found along river banks.
</item 54>

<item 55>
1973 oil crisis
On October 6, 1973, Syria and Egypt, with support from other Arab nations, launched a surprise attack on Israel, on Yom Kippur. This renewal of hostilities in
the Arab–Israeli conflict released the underlying economic pressure on oil prices. At the time, Iran was the world's second-largest oil exporter and a close US
ally. Weeks later, the Shah of Iran said in an interview: "Of course [the price of oil] is going to rise... Certainly! And how!... You've [Western nations]
increased the price of the wheat you sell us by 300 percent, and the same for sugar and cement... You buy our crude oil and sell it back to us, refined as
petrochemicals, at a hundred times the price you've paid us... It's only fair that, from now on, you should pay more for oil. Let's say ten times more."
</item 55>

<item 56>
Near East
Parallel with the growth of specialized agencies for conducting or supporting statescraft in the second half of the 20th century has been the collection of
resources for scholarship and research typically in university settings. Most universities teaching the liberal arts have library and museum collections. These
are not new; however, the erection of these into "centres" of national and international interest in the second half of the 20th century have created larger
databases not available to the scholars of the past. Many of these focus on the Ancient Near East or Near East in the sense of Ancient Near East.
</item 56>

<item 57>
Harare North
After a decade of emigration, Zimbabweans now refer to London as Harare North. The novel being political, the title alludes to
</item 57>

<item 58>
Deuteronilus Mensae
Deuteronilus Mensae is a region on Mars 937 km across and centered at . It covers 344°–325° West and 40°–48° North. Deuteronilus region lies just to the north
of Arabia Terra and is included in the Ismenius Lacus quadrangle. It is along the dichotomy boundary, that is between the old, heavily cratered southern
highlands and the low plains of the northern hemisphere. The region contains flat-topped knobby terrain that may have been formed by glaciers at some time in
the past. Deuteronilus Mensae is to the immediate west of Protonilus Mensae and Ismeniae Fossae. Glaciers persist in the region in modern times, with at least
one glacier estimated to have formed as recently as 100,000 to 10,000 years ago. Recent evidence from the radar on the Mars Reconnaissance Orbiter has shown
that parts of Deuteronilus Mensae do indeed contain ice.
</item 58>

<item 59>
Agriculture in Pennsylvania
Historically, different geographic locations in Pennsylvania were centers for different forms of agricultural production, with fruit production occurring in the
Adams County region, fruit and vegetables in the Lake Erie region, and potatoes in the Lehigh County region. Modern agricultural production in Pennsylvania
includes corn, wheat, oats, barley, sorghum, soybeans, tobacco, sunflowers, potatoes, and sweet potatoes.
</item 59>

<item 60>
Israel
The following day, the armies of four Arab countries—Egypt, Syria, Transjordan and Iraq—entered what had been British Mandatory Palestine, launching the 1948
Arab–Israeli War; Contingents from Yemen, Morocco, Saudi Arabia and Sudan joined the war. The apparent purpose of the invasion was to prevent the establishment
of the Jewish state at inception, and some Arab leaders talked about driving the Jews into the sea. According to Benny Morris, Jews felt that the invading Arab
armies aimed to slaughter the Jews. The Arab league stated that the invasion was to restore law and order and to prevent further bloodshed.
</item 60>

<item 61>
Jews
Genetic studies on Jews show that most Jews worldwide bear a common genetic heritage which originates in the Middle East, and that they bear their strongest
resemblance to the peoples of the Fertile Crescent. The genetic composition of different Jewish groups shows that Jews share a common genetic pool dating back
4,000 years, as a marker of their common ancestral origin. Despite their long-term separation and beside their shared genetic origin, Jews also maintained a
common culture, tradition, and language.
</item 61>

<item 62>
Red Sea
The Red Sea (also the Erythraean Sea) is a seawater inlet of the Indian Ocean, lying between Africa and Asia. The connection to the ocean is in the south
through the Bab el Mandeb strait and the Gulf of Aden. To the north lie the Sinai Peninsula, the Gulf of Aqaba, and the Gulf of Suez (leading to the Suez
Canal). The Red Sea is a Global 200 ecoregion. The sea is underlain by the Red Sea Rift which is part of the Great Rift Valley.
</item 62>

<item 63>
Israel
Since the existence of the earliest Jewish diaspora, many Jews have aspired to return to "Zion" and the "Land of Israel", though the amount of effort that
should be spent towards such an aim was a matter of dispute. The hopes and yearnings of Jews living in exile are an important theme of the Jewish belief system.
After the Jews were expelled from Spain in 1492, some communities settled in Palestine. During the 16th century, Jewish communities struck roots in the Four
Holy Cities—Jerusalem, Tiberias, Hebron, and Safed—and in 1697, Rabbi Yehuda Hachasid led a group of 1,500 Jews to Jerusalem. In the second half of the 18th
century, Eastern European opponents of Hasidism, known as the Perushim, settled in Palestine.
</item 63>

<item 64>
Nile
The Nile (Arabic: النيل‎, written as al-Nīl; pronounced as an-Nīl) is a major north-flowing river in northeastern Africa, and is the longest river in Africa and
the disputed longest river in the world (Brazilian government claims that the Amazon River is longer than the Nile). The Nile, which is about 6,650 km (4,130
mi) long, is an "international" river as its drainage basin covers eleven countries, namely, Tanzania, Uganda, Rwanda, Burundi, the Democratic Republic of the
Congo, Kenya, Ethiopia, Eritrea, South Sudan, Republic of the Sudan and Egypt. In particular, the Nile is the primary water source of Egypt and Sudan.The river
Nile has two major tributaries, the White Nile and Blue Nile. The White Nile is considered to be the headwaters and primary stream of the Nile itself. The Blue
Nile, however, is the source of most of the water and silt. The White Nile is longer and rises in the Great Lakes region of central Africa, with the most
distant source still undetermined but located in either Rwanda or Burundi.
</item 64>

<item 65>
Shield of Solomon
Shield of Solomon is a documentary by Igal Hecht and Chutzpa Productions about the story of four War in Darfur refugees who have found sanctuary in the Jewish
state of Israel.
</item 65>

<item 66>
Hann Land District
Hann Land District is a land district (cadastral division) of Western Australia, located within the Eastern Land Division of the state. It spans roughly 24°00'S
- 25°40'S in latitude and 120°00'E - 121°40'E in longitude, east of the rabbit-proof fence. Part of the Canning Stock Route passes through the south-east of the
district. It is named in honour of explorer Frank Hann.
</item 66>

<item 67>
San Francisco Bay Area
The`` North Bay'' includes Marin, Sonoma, Napa, and Solano counties, and is the largest and least populated subregion. The western counties of Marin and Sonoma
are encased by the Pacific Ocean on the west and the bay on the east, and are characterized by its mountainous and woody terrain. Sonoma and Napa counties are
known internationally for their grape vineyards and wineries, and Solano county to the east, centered around Vallejo, is the fastest growing region in the Bay
Area.
</item 67>

<item 68>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 68>

<item 69>
Northwest Passage
For centuries, European explorers sought a navigable passage as a possible trade route to Asia. An ice - bound northern route was discovered in 1850 by the
Irish explorer Robert McClure; it was through a more southerly opening in an area explored by the Scotsman John Rae in 1854 that Norwegian Roald Amundsen made
the first complete passage in 1903 -- 1906. Until 2009, the Arctic pack ice prevented regular marine shipping throughout most of the year. Arctic sea ice
decline has rendered the waterways more navigable for ice navigation.
</item 69>

<item 70>
Eritrea
In 1922, Benito Mussolini's rise to power in Italy brought profound changes to the colonial government in Italian Eritrea. After il Duce declared the birth of
the Italian Empire in May 1936, Italian Eritrea (enlarged with northern Ethiopia's regions) and Italian Somaliland were merged with the just conquered Ethiopia
in the new Italian East Africa (Africa Orientale Italiana) administrative territory. This Fascist period was characterized by imperial expansion in the name of
a "new Roman Empire". Eritrea was chosen by the Italian government to be the industrial center of Italian East Africa.
</item 70>

<item 71>
Ahron Daum
Die Feiertage Israels, Die jüdischen Feiertage in er Sicht der Tradition (Herchen Verlag, Frankfurt am Main, vol. I, 1993, p. 556, vol. II, 1994, p. 557)
</item 71>

<item 72>
1948 Arab–Israeli War
On 15 May 1948, the ongoing civil war transformed into an inter-state conflict between Israel and the Arab states, following the Israeli Declaration of
Independence the previous day. A combined invasion by Egypt, Jordan and Syria, together with expeditionary forces from Iraq, entered Palestine -- Jordan having
declared privately to Yishuv emissaries on 2 May that it would abide by a decision not to attack the Jewish state. The invading forces took control of the Arab
areas and immediately attacked Israeli forces and several Jewish settlements. The 10 months of fighting, interrupted by several truce periods, took place mostly
on the former territory of the British Mandate and for a short time also in the Sinai Peninsula and southern Lebanon.
</item 72>

<item 73>
Ashkenazi Jews
A study of haplotypes of the Y-chromosome, published in 2000, addressed the paternal origins of Ashkenazi Jews. Hammer et al. found that the Y-chromosome of
Ashkenazi and Sephardic Jews contained mutations that are also common among Middle Eastern peoples, but uncommon in the general European population. This
suggested that the male ancestors of the Ashkenazi Jews could be traced mostly to the Middle East. The proportion of male genetic admixture in Ashkenazi Jews
amounts to less than 0.5% per generation over an estimated 80 generations, with "relatively minor contribution of European Y chromosomes to the Ashkenazim," and
a total admixture estimate "very similar to Motulsky's average estimate of 12.5%." This supported the finding that "Diaspora Jews from Europe, Northwest Africa,
and the Near East resemble each other more closely than they resemble their non-Jewish neighbors." "Past research found that 50–80 percent of DNA from the
Ashkenazi Y chromosome, which is used to trace the male lineage, originated in the Near East," Richards said.
</item 73>

<item 74>
Dornbusch (Hiddensee)
The Dornbusch is a region of low rolling hills in the northern part of the German Baltic Sea island of Hiddensee. It consists mainly of ice age depositions,
that were left behind after the glacier thawed. It is one of three island cores of the Hiddensee responsible for the emergence of the lowland.
</item 74>

<item 75>
Iran
Iran has an area of 1,648,195 km2 (636,372 sq mi). Iran lies between latitudes 24° and 40° N, and longitudes 44° and 64° E. Its borders are with Azerbaijan (611
km or 380 mi, with Azerbaijan-Naxcivan exclave, 179 km or 111 mi) and Armenia (35 km or 22 mi) to the north-west; the Caspian Sea to the north; Turkmenistan
(992 km or 616 mi) to the north-east; Pakistan (909 km or 565 mi) and Afghanistan (936 km or 582 mi) to the east; Turkey (499 km or 310 mi) and Iraq (1,458 km
or 906 mi) to the west; and finally the waters of the Persian Gulf and the Gulf of Oman to the south.
</item 75>

<item 76>
Tel Aviv HaShalom railway station
Tel Aviv HaShalom railway station () is one of the busiest railway stations in Israel, serving most lines of Israel Railways. It is located on HaShalom
Interchange over Ayalon Highway in Tel Aviv. Opened in 1996, the station serves one of the most active business areas in Tel Aviv, as well as the HaKirya IDF
base.
</item 76>

<item 77>
Gazit
Gazit () is a kibbutz in northern Israel. Located in the Galilee, it falls under the jurisdiction of Jezreel Valley Regional Council. In it had a population of
.
</item 77>

<item 78>
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 78>

<item 79>
Haifa District
Haifa District (, "Mehoz Ḥeifa"; ) is an administrative district surrounding the city of Haifa, Israel. The district is one of seven administrative districts of
Israel, and its capital is Haifa. The district land area is 864 km (299.3 mi).
</item 79>

<item 80>
Africa
In the late 19th century, the European imperial powers engaged in a major territorial scramble and occupied most of the continent, creating many colonial
territories, and leaving only two fully independent states: Ethiopia (known to Europeans as ``Abyssinia ''), and Liberia. Egypt and Sudan were never formally
incorporated into any European colonial empire; however, after the British occupation of 1882, Egypt was effectively under British administration until 1922.
</item 80>

<item 81>
Israel
It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of
Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It
contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the
self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally
unrecognized.[note 1]
</item 81>

<item 82>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 82>

<item 83>
Israel
On 11 March 1978, a PLO guerilla raid from Lebanon led to the Coastal Road Massacre. Israel responded by launching an invasion of southern Lebanon to destroy
the PLO bases south of the Litani River. Most PLO fighters withdrew, but Israel was able to secure southern Lebanon until a UN force and the Lebanese army could
take over. The PLO soon resumed its policy of attacks against Israel. In the next few years, the PLO infiltrated the south and kept up a sporadic shelling
across the border. Israel carried out numerous retaliatory attacks by air and on the ground.
</item 83>

<item 84>
Mediterranean Basin
In biogeography, the Mediterranean Basin  (also known as the Mediterranean region or sometimes Mediterranea) is the region of lands around the Mediterranean Sea
that have a Mediterranean climate, with mild, rainy winters and hot, dry summers, which supports characteristic Mediterranean forests, woodlands, and scrub
vegetation.
</item 84>

<item 85>
Ashkenazi Jews
In the generations after emigration from the west, Jewish communities in places like Poland, Russia, and Belarus enjoyed a comparatively stable socio-political
environment. A thriving publishing industry and the printing of hundreds of biblical commentaries precipitated the development of the Hasidic movement as well
as major Jewish academic centers. After two centuries of comparative tolerance in the new nations, massive westward emigration occurred in the 19th and 20th
centuries in response to pogroms in the east and the economic opportunities offered in other parts of the world. Ashkenazi Jews have made up the majority of the
American Jewish community since 1750.
</item 85>

<item 86>
Nilo Syrtis
Nilo Syrtis (or Nilosyrtis) is a region just north of Syrtis Major Planum on Mars, at approximately 23°N, 76°E and an elevation of −0.5 km. It marks a region of
transition (a "crustal dichotomy") between southern highland and northern lowland terrain, and consists of isolated peaks and mesas. On average, the drop in
elevation between the two terrains is 5,500 meters (18,000 feet).
</item 86>

<item 87>
Banu Amela
They trace their genealogy back to Amela bin Saba'a bin Yashjeb bin Ya'arib bin Qahtan who left Yemen after the fourth destruction of the Marib Dam around 200
B.C. They dwelled in Jordan and Syria settling the southern highlands and eastern valley of modern Lebanon.
</item 87>

<item 88>
Ashkenazi Jews
Historical records show evidence of Jewish communities north of the Alps and Pyrenees as early as the 8th and 9th century. By the 11th century Jewish settlers,
moving from southern European and Middle Eastern centers, appear to have begun to settle in the north, especially along the Rhine, often in response to new
economic opportunities and at the invitation of local Christian rulers. Thus Baldwin V, Count of Flanders, invited Jacob ben Yekutiel and his fellow Jews to
settle in his lands; and soon after the Norman Conquest of England, William the Conqueror likewise extended a welcome to continental Jews to take up residence
there. Bishop Rüdiger Huzmann called on the Jews of Mainz to relocate to Speyer. In all of these decisions, the idea that Jews had the know-how and capacity to
jump-start the economy, improve revenues, and enlarge trade seems to have played a prominent role. Typically Jews relocated close to the markets and churches in
town centres, where, though they came under the authority of both royal and ecclesiastical powers, they were accorded administrative autonomy.
</item 88>

<item 89>
Galicia (Spain)
In the 3rd century it was made a province, under the name Gallaecia, which included also northern Portugal, Asturias, and a large section of what today is known
as Castile and León.
</item 89>

<item 90>
Região das Hortênsias
The Região das Hortênsias, in English "Hydrangea Flower Region", is a tourist destination in the Serra Gaúcha region of the state of Rio Grande do Sul, Brazil.
The cities in this region are: Nova Petrópolis, Gramado, Canela and São Francisco de Paula.
</item 90>

<item 91>
Israel
Temperatures in Israel vary widely, especially during the winter. Coastal areas, such as those of Tel Aviv and Haifa, have a typical Mediterranean climate with
cool, rainy winters and long, hot summers. The area of Beersheba and the Northern Negev has a semi-arid climate with hot summers, cool winters and fewer rainy
days than the Mediterranean climate. The Southern Negev and the Arava areas have desert climate with very hot and dry summers, and mild winters with few days of
rain. The highest temperature in the continent of Asia (54.0 °C or 129.2 °F) was recorded in 1942 at Tirat Zvi kibbutz in the northern Jordan river valley.
</item 91>

<item 92>
Orange River
Orange Gariep, Oranje, Senqu River Sunset over the Orange River near Upington in the Northern Cape Countries Lesotho, South Africa, Namibia Tributaries - right
Caledon River, Vaal River, Fish River (Namibia) Landmarks Gariep Dam, Augrabies Falls Source Thaba Putsoa - location Maloti Mountains (Drakensberg), Lesotho -
elevation 3,350 m (10,991 ft) Mouth Alexander Bay - location Atlantic Ocean Length 2,200 km (1,367 mi) Basin 973,000 km (375,677 sq mi) Discharge - average 365
m / s (12,890 cu ft / s) The course and watershed of the Orange River, Caledon River and Vaal River. This map shows a conservative border for the watershed.
Specifically, the Kalahari basin is excluded, as some sources say it is endorheic. Some other sources using computational methods show a basin which includes
parts of Botswana (and hence of the Kalahari).
</item 92>

<item 93>
Hellenistic period
Modern interpretations see this period as a civil war between Hellenized and orthodox forms of Judaism. Out of this revolt was formed an independent Jewish
kingdom known as the Hasmonaean Dynasty, which lasted from 165 BCE to 63 BCE. The Hasmonean Dynasty eventually disintegrated in a civil war, which coincided
with civil wars in Rome. The last Hasmonean ruler, Antigonus II Mattathias, was captured by Herod and executed in 37 BCE. In spite of originally being a revolt
against Greek overlordship, the Hasmonean kingdom and also the Herodian kingdom which followed gradually became more and more hellenized. From 37 BCE to 6 CE,
the Herodian dynasty, Jewish-Roman client kings, ruled Judea. Herod the Great considerably enlarged the Temple (see Herod's Temple), making it one of the
largest religious structures in the world. The style of the enlarged temple and other Herodian architecture shows significant Hellenistic architectural
influence.
</item 93>

<item 94>
Greece
Greece is strategically located at the crossroads of Europe, Asia, and Africa. Situated on the southern tip of the Balkan peninsula, it shares land borders with
Albania to the northwest, the Republic of Macedonia and Bulgaria to the north and Turkey to the northeast. Greece consists of nine geographic regions:
Macedonia, Central Greece, the Peloponnese, Thessaly, Epirus, the Aegean Islands (including the Dodecanese and Cyclades), Thrace, Crete, and the Ionian Islands.
The Aegean Sea lies to the east of the mainland, the Ionian Sea to the west, and the Mediterranean Sea to the south. Greece has the longest coastline on the
Mediterranean Basin and the 11th longest coastline in the world at 13,676 km (8,498 mi) in length, featuring a vast number of islands, of which 227 are
inhabited. Eighty percent of Greece is mountainous, with Mount Olympus being the highest peak at 2,918 metres (9,573 ft).
</item 94>

<item 95>
Christian
The identification of Jesus as the Messiah is not accepted by Judaism. The term for a Christian in Hebrew is נוּצְרי (Notzri—"Nazarene"), a Talmudic term
originally derived from the fact that Jesus came from the Galilean village of Nazareth, today in northern Israel. Adherents of Messianic Judaism are referred to
in modern Hebrew as יְהוּדִים מָשִׁיחַיים (Yehudim Meshihi'im—"Messianic Jews").
</item 95>

<item 96>
Israel
Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎
Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The
country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea.
</item 96>

<item 97>
Hellenistic period
During the Hellenistic period the importance of Greece proper within the Greek-speaking world declined sharply. The great centers of Hellenistic culture were
Alexandria and Antioch, capitals of Ptolemaic Egypt and Seleucid Syria respectively. The conquests of Alexander greatly widened the horizons of the Greek world,
making the endless conflicts between the cities which had marked the 5th and 4th centuries BC seem petty and unimportant. It led to a steady emigration,
particularly of the young and ambitious, to the new Greek empires in the east. Many Greeks migrated to Alexandria, Antioch and the many other new Hellenistic
cities founded in Alexander's wake, as far away as modern Afghanistan and Pakistan.
</item 97>

<item 98>
Galicia (Spain)
The Roman legions first entered the area under Decimus Junius Brutus in 137–136 BC, but the country was only incorporated into the Roman Empire by the time of
Augustus (29 BC – 19 BC). The Romans were interested in Galicia mainly for its mineral resources, most notably gold. Under Roman rule, most Galician hillforts
began to be – sometimes forcibly – abandoned, and Gallaeci served frequently in the Roman army as auxiliary troops. Romans brought new technologies, new travel
routes, new forms of organizing property, and a new language; latin. The Roman Empire established its control over Galicia through camps (castra) as Aquis
Querquennis, Ciadella camp or Lucus Augusti (Lugo), roads (viae) and monuments as the lighthouse known as Tower of Hercules, in Corunna, but the remoteness and
lesser interest of the country since the 2nd century of our era, when the gold mines stopped being productive, led to a lesser degree of Romanization.
</item 98>

<item 99>
Jews
Y DNA studies tend to imply a small number of founders in an old population whose members parted and followed different migration paths. In most Jewish
populations, these male line ancestors appear to have been mainly Middle Eastern. For example, Ashkenazi Jews share more common paternal lineages with other
Jewish and Middle Eastern groups than with non-Jewish populations in areas where Jews lived in Eastern Europe, Germany and the French Rhine Valley. This is
consistent with Jewish traditions in placing most Jewish paternal origins in the region of the Middle East. Conversely, the maternal lineages of Jewish
populations, studied by looking at mitochondrial DNA, are generally more heterogeneous. Scholars such as Harry Ostrer and Raphael Falk believe this indicates
that many Jewish males found new mates from European and other communities in the places where they migrated in the diaspora after fleeing ancient Israel. In
contrast, Behar has found evidence that about 40% of Ashkenazi Jews originate maternally from just four female founders, who were of Middle Eastern origin. The
populations of Sephardi and Mizrahi Jewish communities "showed no evidence for a narrow founder effect." Subsequent studies carried out by Feder et al.
</item 99>

<item 100>
Ashkenazi Jews
A 2001 study by Nebel et al. showed that both Ashkenazi and Sephardic Jewish populations share the same overall paternal Near Eastern ancestries. In comparison
with data available from other relevant populations in the region, Jews were found to be more closely related to groups in the north of the Fertile Crescent.
The authors also report on Eu 19 (R1a) chromosomes, which are very frequent in Central and Eastern Europeans (54%–60%) at elevated frequency (12.7%) in
Ashkenazi Jews. They hypothesized that the differences among Ashkenazim Jews could reflect low-level gene flow from surrounding European populations and/or
genetic drift during isolation. A later 2005 study by Nebel et al., found a similar level of 11.5% of male Ashkenazim belonging to R1a1a (M17+), the dominant
Y-chromosome haplogroup in Central and Eastern Europeans.
</item 100>
=== END ITEM id=da8b06c81333f05d ===
