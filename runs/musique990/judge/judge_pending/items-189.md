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

=== ITEM id=e386bf4ecf3c0441 ===
Gold sentences and facts:
Sentence 0: The flooding of the Nile (Arabic: عيد وفاء النيل ‎, translit. eid wafa al - nayl) has been an important natural cycle in Egypt since ancient times. It is celebrated by Egyptians as an annual holiday for two weeks starting August 15, known as Wafaa El - Nil. It is also celebrated in the Coptic Church by ceremonially throwing a martyr's relic into the river, hence the name, The Martyr's Finger (Coptic: ⲡⲓⲧⲏⲃ ⲛⲙⲁⲣⲧⲏⲣⲟⲥ, Arabic: Esba `al - shahīd ‎). Ancient Egyptians believed that the Nile flooded every year because of Isis's tears of sorrow for her dead husband, Osiris.
  Fact 0.0: The flooding of the Nile (Arabic: eid wafa al-nayl) has been an important natural cycle in Egypt since ancient times.
  Fact 0.1: The flooding of the Nile is celebrated by Egyptians as an annual holiday for two weeks starting August 15.
  Fact 0.2: The annual holiday celebrating the flooding of the Nile is known as Wafaa El-Nil.
  Fact 0.3: The flooding of the Nile is also celebrated in the Coptic Church by ceremonially throwing a martyr's relic into the river.
  Fact 0.4: The Coptic name for this ceremony is The Martyr's Finger (Coptic: ⲡⲓⲧⲏⲃ ⲛⲙⲁⲣⲧⲏⲣⲟⲥ, Arabic: Esba al-shahīd).
  Fact 0.5: Ancient Egyptians believed that the Nile flooded every year because of Isis's tears of sorrow for her dead husband, Osiris.
Sentence 1: With over 90 million inhabitants, Egypt is the most populous country in North Africa and the Arab World, the third-most populous in Africa (after Nigeria and Ethiopia), and the fifteenth-most populous in the world. The great majority of its people live near the banks of the Nile River, an area of about 40,000 square kilometres (15,000 sq mi), where the only arable land is found. The large regions of the Sahara desert, which constitute most of Egypt's territory, are sparsely inhabited. About half of Egypt's residents live in urban areas, with most spread across the densely populated centres of greater Cairo, Alexandria and other major cities in the Nile Delta.
  Fact 1.0: Egypt has over 90 million inhabitants.
  Fact 1.1: Egypt is the most populous country in North Africa and the Arab World.
  Fact 1.2: Egypt is the third-most populous country in Africa, after Nigeria and Ethiopia.
  Fact 1.3: Egypt is the fifteenth-most populous country in the world.
  Fact 1.4: The great majority of Egypt's people live near the banks of the Nile River, in an area of about 40,000 square kilometres (15,000 sq mi).
  Fact 1.5: The only arable land in Egypt is found in the area near the banks of the Nile River.
  Fact 1.6: The large regions of the Sahara desert, which constitute most of Egypt's territory, are sparsely inhabited.
  Fact 1.7: About half of Egypt's residents live in urban areas.
  Fact 1.8: Most urban residents of Egypt are spread across the densely populated centres of greater Cairo, Alexandria and other major cities in the Nile Delta.

Retrieved items:
<item 1>
Black Death
The most widely accepted estimate for the Middle East, including Iraq, Iran and Syria, during this time, is for a death rate of about a third. The Black Death
killed about 40% of Egypt's population. Half of Paris's population of 100,000 people died. In Italy, the population of Florence was reduced from 110–120
thousand inhabitants in 1338 down to 50 thousand in 1351. At least 60% of the population of Hamburg and Bremen perished, and a similar percentage of Londoners
may have died from the disease as well. Interestingly while contemporary reports account of mass burial pits being created in response to the large numbers of
dead, recent scientific investigations of a burial pit in Central London found well-preserved individuals to be buried in isolated, evenly spaced graves,
suggesting at least some pre-planning and Christian burials at this time. Before 1350, there were about 170,000 settlements in Germany, and this was reduced by
nearly 40,000 by 1450.
</item 1>

<item 2>
Nile
The Nile (Arabic: النيل‎, written as al-Nīl; pronounced as an-Nīl) is a major north-flowing river in northeastern Africa, and is the longest river in Africa and
the disputed longest river in the world (Brazilian government claims that the Amazon River is longer than the Nile). The Nile, which is about 6,650 km (4,130
mi) long, is an "international" river as its drainage basin covers eleven countries, namely, Tanzania, Uganda, Rwanda, Burundi, the Democratic Republic of the
Congo, Kenya, Ethiopia, Eritrea, South Sudan, Republic of the Sudan and Egypt. In particular, the Nile is the primary water source of Egypt and Sudan.The river
Nile has two major tributaries, the White Nile and Blue Nile. The White Nile is considered to be the headwaters and primary stream of the Nile itself. The Blue
Nile, however, is the source of most of the water and silt. The White Nile is longer and rises in the Great Lakes region of central Africa, with the most
distant source still undetermined but located in either Rwanda or Burundi.
</item 2>

<item 3>
Nile
It flows north through Tanzania, Lake Victoria, Uganda and South Sudan.  The Blue Nile begins at Lake Tana in Ethiopia and flows into Sudan from the southeast.
The two rivers meet just north of the Sudanese capital of Khartoum.The northern section of the river flows north almost entirely through the Sudanese desert to
Egypt, then ends in a large delta and flows into the Mediterranean Sea. Egyptian civilization and Sudanese kingdoms have depended on the river since ancient
times. Most of the population and cities of Egypt lie along those parts of the Nile valley north of Aswan, and nearly all the cultural and historical sites of
Ancient Egypt are found along river banks.
</item 3>

<item 4>
Egypt
The Byzantines were able to regain control of the country after a brief Sasanian Persian invasion early in the 7th century amidst the Byzantine–Sasanian War of
602–628 during which they established a new short-lived province for ten years known as Sasanian Egypt, until 639–42, when Egypt was invaded and conquered by
the Islamic Empire by the Muslim Arabs. When they defeated the Byzantine Armies in Egypt, the Arabs brought Sunni Islam to the country. Early in this period,
Egyptians began to blend their new faith with indigenous beliefs and practices, leading to various Sufi orders that have flourished to this day. These earlier
rites had survived the period of Coptic Christianity.
</item 4>

<item 5>
Dartford Crossing
The Dartford-Thurrock River Crossing, commonly known as the Dartford Crossing and until 1991 the Dartford Tunnel, is a major road crossing of the River Thames
in England, carrying the A282 road between Dartford in Kent in the south and Thurrock in Essex in the north. It consists of two bored tunnels and the
cable-stayed Queen Elizabeth II Bridge. The only fixed road crossing of the Thames east of Greater London, it is the busiest estuarial crossing in the United
Kingdom, with an average daily use of over 130,000 vehicles. It opened in stages: the west tunnel in 1963, the east tunnel in 1980 and the bridge in 1991. The
crossing, although not officially designated a motorway, is considered part of the M25 motorway's route, using the tunnels northbound and bridge southbound.
Described as one of the most important road crossings in Britain, it suffers from heavy traffic and congestion.
</item 5>

<item 6>
1928 Thames flood
The 1928 Thames flood was a disastrous flood of the River Thames that affected much of riverside London on 7 January 1928, as well as places further downriver.
Fourteen people died and thousands were made homeless when flood waters poured over the top of the Thames Embankment and part of the Chelsea Embankment
collapsed. It was the last major flood to affect central London, and, along with the disastrous North Sea flood of 1953, helped lead to the implementation of
new flood-control measures that culminated in the construction of the Thames Barrier in the 1970s.
</item 6>

<item 7>
Karakum Desert
The desert is crossed by the second largest irrigation canal in the world, the Karakum Canal, which brings water from the Amu Darya to southern regions of the
desert. Construction on the canal was started in 1954 and completed in 1958. It is 1,375 km in length, and carries 13-20 km³ of water annually. Leakages from
the canal have created lakes and ponds along the canal and the rise in groundwater has caused widespread soil salination.
</item 7>

<item 8>
Mississippi River
The Mississippi River is the chief river of the second - largest drainage system on the North American continent, second only to the Hudson Bay drainage system.
Flowing entirely in the United States (although its drainage basin reaches into Canada), it rises in northern Minnesota and meanders slowly southwards for 2,320
miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico. With its many tributaries, the Mississippi's watershed drains all or parts of 31 U.S.
states and 2 Canadian provinces between the Rocky and Appalachian Mountains. The Mississippi ranks as the fourth - longest and fifteenth - largest river in the
world by discharge. The river either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas,
Mississippi, and Louisiana.
</item 8>

<item 9>
Oklahoma City
The city is roughly bisected by the North Canadian River (recently renamed the Oklahoma River inside city limits). The North Canadian once had sufficient flow
to flood every year, wreaking destruction on surrounding areas, including the central business district and the original Oklahoma City Zoo. In the 1940s, a dam
was built on the river to manage the flood control and reduced its level. In the 1990s, as part of the citywide revitalization project known as MAPS, the city
built a series of low-water dams, returning water to the portion of the river flowing near downtown. The city has three large lakes: Lake Hefner and Lake
Overholser, in the northwestern quarter of the city; and the largest, Lake Stanley Draper, in the sparsely populated far southeast portion of the city.
</item 9>

<item 10>
2011 Assiniboine River flood
The 2011 Assiniboine River flood was caused by above average precipitation in Western Manitoba and Saskatchewan. This was a 1 in 300 year flood that affected
much of Western Manitoba. The flooding in Manitoba was expected to mostly involve the 2011 Red River Flood but instead the more severe flooding was found on the
Assiniboine in the west.
</item 10>

<item 11>
Egypt
Cairo University is ranked as 401-500 according to the Academic Ranking of World Universities (Shanghai Ranking) and 551-600 according to QS World University
Rankings. American University in Cairo is ranked as 360 according to QS World University Rankings and Al-Azhar University, Alexandria University and Ain Shams
University fall in the 701+ range. Egypt is currently opening new research institutes for the aim of modernising research in the nation, the most recent example
of which is Zewail City of Science and Technology.
</item 11>

<item 12>
Rhine
The Rhine is the longest river in Germany. It is here that the Rhine encounters some more of its main tributaries, such as the Neckar, the Main and, later, the
Moselle, which contributes an average discharge of more than 300 m3/s (11,000 cu ft/s). Northeastern France drains to the Rhine via the Moselle; smaller rivers
drain the Vosges and Jura Mountains uplands. Most of Luxembourg and a very small part of Belgium also drain to the Rhine via the Moselle. As it approaches the
Dutch border, the Rhine has an annual mean discharge of 2,290 m3/s (81,000 cu ft/s) and an average width of 400 m (1,300 ft).
</item 12>

<item 13>
2007 Shandong coal mine flood
The 2007 Shandong coal mine flood was an incident that occurred on August 17, 2007 in Xintai, Shandong, People's Republic of China, when heavy rain caused a
river to burst a levee creating a flood into two mine shafts. By 8:50 am (1:50GMT), the mine was inundated underwater.
</item 13>

<item 14>
Lake Manzala
Lake Manzala ( "baḥīrat manzala"), also Manzaleh, is a brackish lake, sometimes called a lagoon, in northeastern Egypt on the Nile Delta near Port Said and a
few miles from the ancient ruins at Tanis. It is the largest of the northern deltaic lakes of Egypt. As of 2008 it is 47 km long and 30 km wide.
</item 14>

<item 15>
Egypt
With over 90 million inhabitants, Egypt is the most populous country in North Africa and the Arab World, the third-most populous in Africa (after Nigeria and
Ethiopia), and the fifteenth-most populous in the world. The great majority of its people live near the banks of the Nile River, an area of about 40,000 square
kilometres (15,000 sq mi), where the only arable land is found. The large regions of the Sahara desert, which constitute most of Egypt's territory, are sparsely
inhabited. About half of Egypt's residents live in urban areas, with most spread across the densely populated centres of greater Cairo, Alexandria and other
major cities in the Nile Delta.
</item 15>

<item 16>
Ministry of Finance (Egypt)
The Ministry of Finance of Egypt is part of the Cabinet of Egypt. It is responsible for increasing the rate of economic growth and job creation, thus
contributing to raising the standard of living of the individual and society as a whole. The current minister is Amr El-Garhy. It is located in Ministry of
Finance Towers, Nasr City.
</item 16>

<item 17>
Egypt
Ethnic Egyptians are by far the largest ethnic group in the country, constituting 91% of the total population. Ethnic minorities include the Abazas, Turks,
Greeks, Bedouin Arab tribes living in the eastern deserts and the Sinai Peninsula, the Berber-speaking Siwis (Amazigh) of the Siwa Oasis, and the Nubian
communities clustered along the Nile. There are also tribal Beja communities concentrated in the south-eastern-most corner of the country, and a number of Dom
clans mostly in the Nile Delta and Faiyum who are progressively becoming assimilated as urbanisation increases.
</item 17>

<item 18>
Gamal Abdel Nasser
During the presidential referendum in Egypt, Nasser was re-elected to a second term as UAR president and took his oath on 25 March 1965. He was the only
candidate for the position, with virtually all of his political opponents forbidden by law from running for office, and his fellow party members reduced to mere
followers. That same year, Nasser had the Muslim Brotherhood chief ideologue Sayyed Qutb imprisoned. Qutb was charged and found guilty by the court of plotting
to assassinate Nasser, and was executed in 1966. Beginning in 1966, as Egypt's economy slowed and government debt became increasingly burdensome, Nasser began
to ease state control over the private sector, encouraging state-owned bank loans to private business and introducing incentives to increase exports. During the
60's, the Egyptian economy went from sluggishness to the verge of collapse, the society became less free, and Nasser's appeal waned considerably.
</item 18>

<item 19>
Flooding of the Nile
The flooding of the Nile (Arabic: عيد وفاء النيل ‎, translit. eid wafa al - nayl) has been an important natural cycle in Egypt since ancient times. It is
celebrated by Egyptians as an annual holiday for two weeks starting August 15, known as Wafaa El - Nil. It is also celebrated in the Coptic Church by
ceremonially throwing a martyr's relic into the river, hence the name, The Martyr's Finger (Coptic: ⲡⲓⲧⲏⲃ ⲛⲙⲁⲣⲧⲏⲣⲟⲥ, Arabic: Esba `al - shahīd ‎). Ancient
Egyptians believed that the Nile flooded every year because of Isis's tears of sorrow for her dead husband, Osiris.
</item 19>

<item 20>
Ancient Egyptian agriculture
The civilization of Ancient Egypt was indebted to the Nile River and its dependable seasonal flooding. The river's predictability and the fertile soil allowed
the Egyptians to build an empire on the basis of great agricultural wealth. Egyptians are credited as being one of the first groups of people to practice
agriculture on a large scale. This was possible because of the ingenuity of the Egyptians as they developed basin irrigation. Their farming practices allowed
them to grow staple food crops, especially grains such as wheat and barley, and industrial crops, such as flax and papyrus.
</item 20>

<item 21>
Geography of the United States
In central portions of the U.S., tornadoes are more common than anywhere else on Earth and touch down most commonly in the spring and summer. Deadly and
destructive hurricanes occur almost every year along the Atlantic seaboard and the Gulf of Mexico. The Appalachian region and the Midwest experience the worst
floods, though virtually no area in the U.S. is immune to flooding. The Southwest has the worst droughts; one is thought to have lasted over 500 years and to
have hurt Ancestral Pueblo peoples. The West is affected by large wildfires each year.
</item 21>

<item 22>
2008 Sichuan earthquake
As a result of the magnitude 7.9 earthquake and the many strong aftershocks, many rivers became blocked by large landslides, which resulted in the formation of
"quake lakes" behind the blockages; these massive amounts of water were pooling up at a very high rate behind the natural landslide dams and it was feared that
the blockages would eventually crumble under the weight of the ever-increasing water mass, potentially endangering the lives of millions of people living
downstream. As of May 27, 2008, 34 lakes had formed due to earthquake debris blocking and damming rivers, and it was estimated that 28 of them were still of
potential danger to the local people. Entire villages had to be evacuated because of the resultant flooding.
</item 22>

<item 23>
Egypt
The Pew Forum on Religion & Public Life ranks Egypt as the fifth worst country in the world for religious freedom. The United States Commission on International
Religious Freedom, a bipartisan independent agency of the US government, has placed Egypt on its watch list of countries that require close monitoring due to
the nature and extent of violations of religious freedom engaged in or tolerated by the government. According to a 2010 Pew Global Attitudes survey, 84% of
Egyptians polled supported the death penalty for those who leave Islam; 77% supported whippings and cutting off of hands for theft and robbery; and 82% support
stoning a person who commits adultery.
</item 23>

<item 24>
Upper and Lower Egypt
The two kingdoms of Upper and Lower Egypt were united c. 3000 BC, but each maintained its own regalia: the hedjet or White Crown for Upper Egypt and the deshret
or Red Crown for Lower Egypt. Thus, the pharaohs were known as the rulers of the Two Lands, and wore the pschent, a double crown, each half representing
sovereignty of one of the kingdoms. Ancient Egyptian tradition credited Menes, now believed to be the same as Narmer, as the king who united Upper and Lower
Egypt. On the Narmer Palette the king is depicted wearing the Red Crown in one scene and the White crown in another, and thereby showing his rule over both
Lands.
</item 24>

<item 25>
Mississippi River
The Mississippi River has the world's fourth - largest drainage basin (``watershed ''or`` catchment''). The basin covers more than 1,245,000 square miles
(3,220,000 km), including all or parts of 31 U.S. states and two Canadian provinces. The drainage basin empties into the Gulf of Mexico, part of the Atlantic
Ocean. The total catchment of the Mississippi River covers nearly 40% of the landmass of the continental United States. The highest point within the watershed
is also the highest point of the Rocky Mountains, Mount Elbert at 14,440 feet (4,400 m).
</item 25>

<item 26>
Kentucky River
The Kentucky River is a tributary of the Ohio River, long, in the U.S. Commonwealth of Kentucky. The river and its tributaries drain much of the central region
of the state, with its upper course passing through the coal-mining regions of the Cumberland Mountains, and its lower course passing through the Bluegrass
region in the north central part of the state. Its watershed encompasses about . It supplies drinking water to about one-sixth of the population of the
Commonwealth of Kentucky.
</item 26>

<item 27>
Ahmed Salah Hosny
Ahmed Salah Mohammed Hosny Hassan (born 11 July 1979) is a footballer from Egypt who played for VfB Stuttgart and the Egypt national football team. Recently,
Hosny turned to art since he has worked with Amr Diab and Mohamed Hamaki in composing songs in their music albums, and most recently he has played a role (Fu'ad
Hareedy) in the Egyptian series "Sharbat Looz" which has been premiered in the holy month of Ramadan (July 2012).
</item 27>

<item 28>
Imbaba Bridge
The Imbaba Bridge is a major railway bridge located in Cairo, Egypt across the Nile River. It is located about 935 kilometers downstream from Aswan Dam. Imbaba
Bridge is currently the only railway bridge across the Nile in Cairo. The current version of the bridge was built between 1912 and 1924 by the Belgian firm
Baume-Marpent.
</item 28>

<item 29>
Egypt
Although Egypt was a majority Christian country before the 7th Century, after Islam arrived, the country was slowly Islamified to become a majority Muslim
country. Egypt emerged as a centre of politics and culture in the Muslim world. Under Anwar Sadat, Islam became the official state religion and Sharia the main
source of law. It is estimated that 15 million Egyptians follow Native Sufi orders, with the Sufi leadership asserting that the numbers are much greater as many
Egyptian Sufis are not officially registered with a Sufi order.
</item 29>

<item 30>
Ohio River
The river then follows a roughly southwest and then west - northwest course until Cincinnati, before bending to a west - southwest course for most of its
length. The course forms the northern borders of West Virginia and Kentucky; and the southern borders of Ohio, Indiana and Illinois, until it joins the
Mississippi River at the city of Cairo, Illinois.
</item 30>

<item 31>
Nile
The source of the Nile is sometimes considered to be Lake Victoria, but the lake has feeder rivers of considerable size. The Kagera River, which flows into Lake
Victoria near the Tanzanian town of Bukoba, is the longest feeder, although sources do not agree on which is the longest tributary of the Kagera and hence the
most distant source of the Nile itself. It is either the Ruvyironza, which emerges in Bururi Province, Burundi, or the Nyabarongo, which flows from Nyungwe
Forest in Rwanda. The two feeder rivers meet near Rusumo Falls on the Rwanda - Tanzania border.
</item 31>

<item 32>
Nile
The Nile (Arabic: النيل ‎) is a major north - flowing river in northeastern Africa, and is commonly regarded as the longest river in the world, though some
sources cite the Amazon River as the longest. The Nile, which is 6,853 km (4,258 miles) long, is an ``international ''river as its drainage basin covers eleven
countries, namely, Tanzania, Uganda, Rwanda, Burundi, the Democratic Republic of the Congo, Kenya, Ethiopia, Eritrea, South Sudan, Republic of the Sudan and
Egypt. In particular, the Nile is the primary water source of Egypt and Sudan.
</item 32>

<item 33>
Egypt
Egypt has one of the longest histories of any modern country, arising in the tenth millennium BC as one of the world's first nation states. Considered a cradle
of civilisation, Ancient Egypt experienced some of the earliest developments of writing, agriculture, urbanisation, organised religion and central government.
Iconic monuments such as the Giza Necropolis and its Great Sphinx, as well the ruins of Memphis, Thebes, Karnak, and the Valley of the Kings, reflect this
legacy and remain a significant focus of archaeological study and popular interest worldwide. Egypt's rich cultural heritage is an integral part of its national
identity, having endured, and at times assimilated, various foreign influences, including Greek, Persian, Roman, Arab, Ottoman, and European. Although
Christianised in the first century of the Common Era, it was subsequently Islamised due to the Islamic conquests of the seventh century.
</item 33>

<item 34>
Red Sea
The Red Sea (also the Erythraean Sea) is a seawater inlet of the Indian Ocean, lying between Africa and Asia. The connection to the ocean is in the south
through the Bab el Mandeb strait and the Gulf of Aden. To the north lie the Sinai Peninsula, the Gulf of Aqaba, and the Gulf of Suez (leading to the Suez
Canal). The Red Sea is a Global 200 ecoregion. The sea is underlain by the Red Sea Rift which is part of the Great Rift Valley.
</item 34>

<item 35>
Maria River (Australia)
Maria River, a watercourse of the Hastings River catchment, is located in the Mid North Coast region of New South Wales, Australia.
</item 35>

<item 36>
Egypt
Egypt also hosts an unknown number of refugees and asylum seekers, estimated to be between 500,000 and 3 million. There are some 70,000 Palestinian refugees,
and about 150,000 recently arrived Iraqi refugees, but the number of the largest group, the Sudanese, is contested.[nb 1] The once-vibrant and ancient Greek and
Jewish communities in Egypt have almost disappeared, with only a small number remaining in the country, but many Egyptian Jews visit on religious or other
occasions and tourism. Several important Jewish archaeological and historical sites are found in Cairo, Alexandria and other cities.
</item 36>

<item 37>
Oxyrhynchus
For more than 1000 years, the inhabitants of Bahnasa dumped garbage at a series of sites out in the desert sands beyond the town limits. The fact that the town
was built on a canal rather than on the Nile itself was important, because this meant that the area did not flood every year with the rising of the river, as
did the districts along the riverbank. When the canals dried up, the water table fell and never rose again. The area west of the Nile has virtually no rain, so
the garbage dumps of Oxyrhynchus were gradually covered with sand and were forgotten for another 1000 years.
</item 37>

<item 38>
Orange River
Orange Gariep, Oranje, Senqu River Sunset over the Orange River near Upington in the Northern Cape Countries Lesotho, South Africa, Namibia Tributaries - right
Caledon River, Vaal River, Fish River (Namibia) Landmarks Gariep Dam, Augrabies Falls Source Thaba Putsoa - location Maloti Mountains (Drakensberg), Lesotho -
elevation 3,350 m (10,991 ft) Mouth Alexander Bay - location Atlantic Ocean Length 2,200 km (1,367 mi) Basin 973,000 km (375,677 sq mi) Discharge - average 365
m / s (12,890 cu ft / s) The course and watershed of the Orange River, Caledon River and Vaal River. This map shows a conservative border for the watershed.
Specifically, the Kalahari basin is excluded, as some sources say it is endorheic. Some other sources using computational methods show a basin which includes
parts of Botswana (and hence of the Kalahari).
</item 38>

<item 39>
Congo River
The sources of the Congo are in the highlands and mountains of the East African Rift, as well as Lake Tanganyika and Lake Mweru, which feed the Lualaba River,
which then becomes the Congo below Boyoma Falls. The Chambeshi River in Zambia is generally taken as the source of the Congo in line with the accepted practice
worldwide of using the longest tributary, as with the Nile River.
</item 39>

<item 40>
Cumberland River
Although the Cumberland River basin is predominantly rural, there are also some large cities on the river, including Nashville and Clarksville, both in
Tennessee. In addition, the river system has been extensively developed for flood control, with major dams impounding both the main stem and many of its
important tributaries.
</item 40>

<item 41>
Kathmandu
The Bagmati River which flows through Kathmandu is considered a holy river both by Hindus and Buddhists, and many Hindu temples are located on the banks of this
river. The importance of the Bagmati also lies in the fact that Hindus are cremated on its banks, and Kirants are buried in the hills by its side. According to
the Nepali Hindu tradition, the dead body must be dipped three times into the Bagmati before cremation. The chief mourner (usually the first son) who lights the
funeral pyre must take a holy riverwater bath immediately after cremation. Many relatives who join the funeral procession also take bath in the Bagmati River or
sprinkle the holy water on their bodies at the end of cremation as the Bagmati is believed to purify people spiritually.
</item 41>

<item 42>
Niagara Falls
The peak flow over Horseshoe Falls was recorded at 225,000 cubic feet (6,400 m) per second. The average annual flow rate is 85,000 cubic feet (2,400 m) per
second. Since the flow is a direct function of the Lake Erie water elevation, it typically peaks in late spring or early summer. During the summer months, at
least 100,000 cubic feet (2,800 m) per second of water traverses the falls, some 90% of which goes over the Horseshoe Falls, while the balance is diverted to
hydroelectric facilities. This is accomplished by employing a weir -- the International Control Dam -- with movable gates upstream from the Horseshoe Falls. The
falls' flow is further halved at night, and, during the low tourist season in the winter, remains a minimum of 50,000 cubic feet (1,400 m) per second. Water
diversion is regulated by the 1950 Niagara Treaty and is administered by the International Niagara Board of Control (IJC).
</item 42>

<item 43>
Mexico City
The city grew as the population did, coming up against the lake's waters. As the depth of the lake water fluctuated, Mexico City was subject to periodic
flooding. A major labor draft, the desagüe, compelled thousands of Indians over the colonial period to work on infrastructure to prevent flooding. Floods were
not only an inconvenience but also a health hazard, since during flood periods human waste polluted the city's streets. By draining the area, the mosquito
population dropped as did the frequency of the diseases they spread. However, draining the wetlands also changed the habitat for fish and birds and the areas
accessible for Indian cultivation close to the capital.
</item 43>

<item 44>
Swampy Plain River
Swampy Plain River (and in some places Swampy Plains River), a perennial stream that is part of the Murray catchment within the Murray–Darling basin, is located
in the Snowy Mountains bioregion of New South Wales, Australia.
</item 44>

<item 45>
Danube
The Danube was once a long-standing frontier of the Roman Empire, and today flows through 10 countries, more than any other river in the world. Originating in
Germany, the Danube flows southeast for , passing through or bordering Austria, Slovakia, Hungary, Croatia, Serbia, Romania, Bulgaria, Moldova and Ukraine
before draining into the Black Sea. Its drainage basin extends into nine more countries.
</item 45>

<item 46>
Gamal Abdel Nasser
By the end of 1957, Nasser nationalized all remaining British and French assets in Egypt, including the tobacco, cement, pharmaceutical, and phosphate
industries. When efforts to offer tax incentives and attract outside investments yielded no tangible results, he nationalized more companies and made them a
part of his economic development organization. He stopped short of total government control: two-thirds of the economy was still in private hands. This effort
achieved a measure of success, with increased agricultural production and investment in industrialization. Nasser initiated the Helwan steelworks, which
subsequently became Egypt's largest enterprise, providing the country with product and tens of thousands of jobs. Nasser also decided to cooperate with the
Soviet Union in the construction of the Aswan Dam to replace the withdrawal of US funds.
</item 46>

<item 47>
Water supply and sanitation in South Africa
Total annual water withdrawal was estimated at 12.5 km3 in 2000, of which about 17% was for municipal water use. In the northern parts of the country, both
surface water and groundwater resources are nearly fully developed and utilised. In the well - watered southeastern regions of the country significant
undeveloped and little - used resources exist. The Gauteng area around Johannesburg, which is very water scarce, receives water from various dams in the area
such as the Vaal Dam and imports water from the Orange River system through the Lesotho Highlands Water Project, in particular from the Katse Dam. Cape Town
receives its drinking water from an extensive system of rivers and dams, including the Berg River Dam.
</item 47>

<item 48>
Parramatta River
The Parramatta River is an intermediate tide dominated, drowned valley estuary located in Sydney, New South Wales, Australia. With an average depth of , the
Parramatta River is the main tributary of Sydney Harbour, a branch of Port Jackson. Secondary tributaries include the smaller Lane Cove and Duck rivers.
</item 48>

<item 49>
Econlockhatchee River
The Econlockhatchee River (Econ River for short) is an north-flowing blackwater tributary of the St. Johns River, the longest river in the U.S. state of
Florida. The Econ River flows through Osceola, Orange, and Seminole counties in Central Florida, just east of the Orlando Metropolitan Area (east of State Road
417). It is a designated Outstanding Florida Waters.
</item 49>

<item 50>
Water resources of China
Chinese environmental activist and journalist Ma Jun warned in 2006 that China is facing a water crisis that includes water shortages, water pollution and a
deterioration in water quality. Ma argued that 400 out of 600 cities in China are facing water shortages to varying degrees, including 30 out of the 32 largest
cities. Furthermore, Ma argued, discharges of waste water have increased continually over the years 2001 - 2006, and that 300 million peasants' drinking water
is not safe. He warned: ``In the north, due to the drying up of the surface water, the underground water has been over-extracted. The water shortage in the
north could have drastic affects because almost half of China's population lives on only 15 percent of its water. The situation is not sustainable. Though the
south has abundant water, there is a lack of clean water due to serious water pollution. Even water - abundant deltas like the Yangtze and the Pearl River
suffer from water shortages. ''
</item 50>
=== END ITEM id=e386bf4ecf3c0441 ===

=== ITEM id=593e9fcaf4fdb1b5 ===
Gold sentences and facts:
Sentence 0: Smallwood moved to New Orleans where he worked for Burroughs Corporation (later Unisys after a merger with Sperry) implementing mainframe computer and document management systems for commercial banks and the Federal Reserve Bank branch in New Orleans. Later he worked for Wang Laboratories where he implemented some of the first commercially available document imaging systems, and law firm software.
  Fact 0.0: Smallwood moved to New Orleans.
  Fact 0.1: Smallwood worked for Burroughs Corporation in New Orleans.
  Fact 0.2: Burroughs Corporation was later renamed Unisys after a merger with Sperry.
  Fact 0.3: Smallwood implemented mainframe computer and document management systems for commercial banks.
  Fact 0.4: Smallwood implemented mainframe computer and document management systems for the Federal Reserve Bank branch in New Orleans.
  Fact 0.5: Smallwood later worked for Wang Laboratories.
  Fact 0.6: At Wang Laboratories, Smallwood implemented some of the first commercially available document imaging systems.
  Fact 0.7: At Wang Laboratories, Smallwood implemented law firm software.
Sentence 1: Unisys was formed in 1986 through the merger of mainframe corporations Sperry and Burroughs, with Burroughs buying Sperry for $4.8 billion. The name was chosen from over 31,000 submissions in an internal competition when Christian L Machen submitted the word "Unisys" which was composed of parts of the words "united", "information" and "systems".
  Fact 1.0: Unisys was formed in 1986.
  Fact 1.1: Unisys was formed through the merger of mainframe corporations Sperry and Burroughs.
  Fact 1.2: Burroughs bought Sperry for $4.8 billion.
  Fact 1.3: The name Unisys was chosen from over 31,000 submissions in an internal competition.
  Fact 1.4: Christian L Machen submitted the word "Unisys".
  Fact 1.5: The word "Unisys" was composed of parts of the words "united", "information" and "systems".

Retrieved items:
<item 1>
Bank of America Home Loans
On January 11, 2008, Bank of America announced that it planned to purchase Countrywide Financial for $4.1 billion in stock. On June 5, 2008, Bank of America
Corporation announced it had received approval from the Board of Governors of the Federal Reserve System to purchase Countrywide Financial Corporation. Then, on
June 25, 2008, Countrywide announced it had received the approval of 69% of its shareholders to the planned merger with Bank of America. On July 1, 2008, Bank
of America Corporation completed its purchase of Countrywide Financial Corporation. In 1997, Countrywide had spun off Countrywide Mortgage Investment as an
independent company called IndyMac Bank. Federal regulators seized IndyMac on July 11, 2008, after a week - long bank run.
</item 1>

<item 2>
Abraham & Straus
BULLET::::- 1900's - Federated Department Stores, Inc. was formed in 1900 as a holding company by several family-owned department stores, including Abraham &
Straus, F&R Lazarus & Co. (along with its Cincinnati-based subsidiary, Shillito's), and Filene's of Boston. Corporate offices established in Columbus, Ohio,
later moved to Cincinnati. In 1992, Federated Department Stores merges with Allied Stores Corporation. The A&S and Jordan Marsh divisions were consolidated,
forming the A&S/Jordan Marsh division, headquartered in Brooklyn, NY. Early in the new year, Macy's files for bankruptcy protection under Chapter 11. In 1994
the Federated Department Stores acquired the now bankrupt R.H. Macy & Company and combines Macy's, headquartered in New York City, with A&S/Jordan Marsh. In
1995, the name Abraham & Straus is dropped in favor of the more widely known name Macy's, and Macy's East is formed. Other A&S locations were converted to
Stern's.
</item 2>

<item 3>
Bank of America
In 2004, Bank of America announced it would purchase Boston - based bank FleetBoston Financial for $47 billion in cash and stock. By merging with Bank of
America, all of its banks and branches were given the Bank of America logo. At the time of merger, FleetBoston was the seventh largest bank in United States
with $197 billion in assets, over 20 million customers and revenue of $12 billion. Hundreds of FleetBoston workers lost their jobs or were demoted, according to
The Boston Globe.
</item 3>

<item 4>
Sony Music
ARC was acquired in 1938 by the Columbia Broadcasting System (CBS, which, in turn, had been formed by the Columbia Phonograph Company, but then sold off). ARC
was renamed Columbia Recording Corporation. The Columbia Phonograph Company had international subsidiaries and affiliates such as the Columbia Graphophone
Company in the United Kingdom, but they were sold off prior to CBS acquiring American Columbia. RCA Victor Records executive Ted Wallerstein convinced CBS head
William S. Paley to buy ARC and Paley made Wallerstein head of the newly acquired record company. The renamed company made Columbia its flagship label with Okeh
its subsidiary label while deemphasizing ARC's other labels. This allowed ARC's leased labels Brunswick Records and Vocalion Records to revert to former owner
Warner Bros. which sold the labels to Decca Records. Columbia kept the Brunswick catalogue recorded from December 1931 onward which was reissued on the Columbia
label as well as the Vocalion label material from the same time period which was reissued on the Okeh label.
</item 4>

<item 5>
Unisys
Unisys was formed in 1986 through the merger of mainframe corporations Sperry and Burroughs, with Burroughs buying Sperry for $4.8 billion. The name was chosen
from over 31,000 submissions in an internal competition when Christian L Machen submitted the word "Unisys" which was composed of parts of the words "united",
"information" and "systems".
</item 5>

<item 6>
Sony Music
In 1929, ARC was founded through a merger of several smaller record companies, which, ultimately, transformed into one enterprise known as SME. In the depths of
the Great Depression, the Columbia Phonograph Company (founded in 1888) in the U.S. (including its Okeh Records subsidiary) was acquired by ARC in 1934.
</item 6>

<item 7>
MicroProse
In 1993, the company lost most of their UK-based personnel and became a subsidiary of Spectrum HoloByte. Subsequent cuts and corporate policies led to Sid
Meier, Jeff Briggs and Brian Reynolds leaving and forming Firaxis Games in 1996, as MicroProse closed its ex-Simtex development studio in Austin, Texas. In
1998, following an unsuccessful buyout attempt by GT Interactive Software, the struggling MicroProse (Spectrum HoloByte) became a wholly owned subsidiary of
Hasbro Interactive and its development studios in Alameda, California and Chapel Hill, North Carolina were closed the following year. In 2001, MicroProse ceased
to exist as an entity and Hasbro Interactive sold the MicroProse intellectual properties to Infogrames Entertainment, SA. MicroProse UK's former main office in
Chipping Sodbury was closed in 2002, followed by the company's former headquarters in Hunt Valley, Maryland in 2003.
</item 7>

<item 8>
John Burroughs Medal
The "John Burroughs Medal" , named for nature writer John Burroughs (1837–1921), is awarded each year in April by the John Burroughs Association to the author
of a book that the association has judged to be distinguished in the field of natural history. Only twice has the award been given to a work of fiction.
</item 8>

<item 9>
Sony Music
In 1960, Columbia/CBS began negotiations with its main international distributor Philips Records with the goal of CBS starting its own global record company.
Philips' acquisition of Mercury Records in the US in 1961 paved the way for this. CBS only had the rights to the Columbia name in North America; therefore the
international arm founded in 1961 and launched in 1962 utilized the "CBS Records" name only, with Philips Records distributing the label in Europe. CBS's
Mexican record company, Discos Columbia, was renamed Discos CBS by 1963.
</item 9>

<item 10>
Robert Smallwood
Smallwood moved to New Orleans where he worked for Burroughs Corporation (later Unisys after a merger with Sperry) implementing mainframe computer and document
management systems for commercial banks and the Federal Reserve Bank branch in New Orleans. Later he worked for Wang Laboratories where he implemented some of
the first commercially available document imaging systems, and law firm software.
</item 10>
=== END ITEM id=593e9fcaf4fdb1b5 ===

=== ITEM id=80d37ac04af4c170 ===
Gold sentences and facts:
Sentence 0: Batman: Under the Red Hood is a 2010 American animated superhero direct - to - video film produced by Warner Bros. Animation and released by Warner Home Video. It is the eighth feature in the DC Universe Animated Original Movies series. It was released on July 27, 2010. The film stars Bruce Greenwood as Bruce Wayne / Batman, Jensen Ackles as the Red Hood / Jason Todd, John DiMaggio as the Joker, Neil Patrick Harris as Nightwing / Dick Grayson, Jason Isaacs as Ra's al Ghul, and Wade Williams as Black Mask. The screenplay was written by Judd Winick, who also wrote the ``Under the Hood ''run in the monthly Batman comic.
  Fact 0.0: Batman: Under the Red Hood is a 2010 American animated superhero direct-to-video film.
  Fact 0.1: Batman: Under the Red Hood was produced by Warner Bros. Animation.
  Fact 0.2: Batman: Under the Red Hood was released by Warner Home Video.
  Fact 0.3: Batman: Under the Red Hood is the eighth feature in the DC Universe Animated Original Movies series.
  Fact 0.4: Batman: Under the Red Hood was released on July 27, 2010.
  Fact 0.5: Bruce Greenwood stars as Bruce Wayne / Batman in Batman: Under the Red Hood.
  Fact 0.6: Jensen Ackles stars as the Red Hood / Jason Todd in Batman: Under the Red Hood.
  Fact 0.7: John DiMaggio stars as the Joker in Batman: Under the Red Hood.
  Fact 0.8: Neil Patrick Harris stars as Nightwing / Dick Grayson in Batman: Under the Red Hood.
  Fact 0.9: Jason Isaacs stars as Ra's al Ghul in Batman: Under the Red Hood.
  Fact 0.10: Wade Williams stars as Black Mask in Batman: Under the Red Hood.
  Fact 0.11: Judd Winick wrote the screenplay for Batman: Under the Red Hood.
  Fact 0.12: Judd Winick also wrote the 'Under the Hood' run in the monthly Batman comic.
Sentence 1: Neil Patrick Harris (born June 15, 1973) is an American actor, comedian, magician, and singer, known primarily for his comedy roles on television and his dramatic and musical stage roles. On television, he is known for playing the title character on Doogie Howser, M.D. (1989 -- 1993), Barney Stinson on How I Met Your Mother (2005 -- 2014, for which he was nominated for four Emmy Awards), and Count Olaf on A Series of Unfortunate Events (2017 onward).
  Fact 1.0: Neil Patrick Harris was born June 15, 1973.
  Fact 1.1: Neil Patrick Harris is an American actor.
  Fact 1.2: Neil Patrick Harris is an American comedian.
  Fact 1.3: Neil Patrick Harris is an American magician.
  Fact 1.4: Neil Patrick Harris is an American singer.
  Fact 1.5: Neil Patrick Harris is known primarily for his comedy roles on television.
  Fact 1.6: Neil Patrick Harris is known for his dramatic and musical stage roles.
  Fact 1.7: Neil Patrick Harris played the title character on Doogie Howser, M.D. from 1989 to 1993.
  Fact 1.8: Neil Patrick Harris played Barney Stinson on How I Met Your Mother from 2005 to 2014.
  Fact 1.9: Neil Patrick Harris was nominated for four Emmy Awards for playing Barney Stinson on How I Met Your Mother.
  Fact 1.10: Neil Patrick Harris plays Count Olaf on A Series of Unfortunate Events from 2017 onward.

Retrieved items:
<item 1>
Damian Wayne
Having grown up in a laboratory, Damian Wayne as a pre-adolescent is left by his mother in the care of his father, who had been unaware of his son's existence.
He is violent and self - important and was trained by the League of Assassins, learning to kill at a young age, which troubles the relationship with his father,
who refuses to kill. However, the Dark Knight does care for his lost progeny. After the events of Batman R.I.P. and Batman: Battle for the Cowl, he takes the
role of Robin at ten years of age, becoming the fifth person to use the Robin persona. He first worked with Dick Grayson before going to work alongside his
father, upon the original's return to the role of Batman. He continued to serve as Robin until 2013's Batman, Inc. # 8, in which he is killed by the Heretic, an
agent of his mother and his own artificially - aged clone. In 2014's Batman and Robin vol. 2, # 37, Batman resurrects Damian Wayne.
</item 1>

<item 2>
Robin (character)
Robin is the name of several fictional superheroes appearing in American comic books published by DC Comics. The character was originally created by Bob Kane,
Bill Finger, and Jerry Robinson, to serve as a junior counterpart to the superhero Batman. The character's first incarnation, Dick Grayson, debuted in Detective
Comics # 38 (April 1940). Conceived as a way to attract young readership, Robin garnered overwhelmingly positive critical reception, doubling the sales of the
Batman titles. The early adventures of Robin included Star Spangled Comics # 65 -- 130 (1947 -- 1952), which was the character's first solo feature. Robin made
regular appearances in Batman related comic books and other DC Comics publications from 1940 through the early 1980s until the character set aside the Robin
identity and became the independent superhero Nightwing. The team of Batman and Robin has commonly been referred to as the Caped Crusaders or Dynamic Duo.
</item 2>

<item 3>
Neil Patrick Harris
Neil Patrick Harris (born June 15, 1973) is an American actor, comedian, magician, and singer, known primarily for his comedy roles on television and his
dramatic and musical stage roles. On television, he is known for playing the title character on Doogie Howser, M.D. (1989 -- 1993), Barney Stinson on How I Met
Your Mother (2005 -- 2014, for which he was nominated for four Emmy Awards), and Count Olaf on A Series of Unfortunate Events (2017 onward).
</item 3>

<item 4>
Mr. Freeze
Mr. Freeze was played by George Sanders, Otto Preminger, and Eli Wallach in the original Batman television series, by Arnold Schwarzenegger in the 1997 film
Batman & Robin, and by Nathan Darrow on the TV series Gotham. He was voiced by Michael Ansara in Batman: The Animated Series, by Clancy Brown in The Batman, and
by Maurice LaMarche in the Batman: Arkham video game franchise. IGN's list of the Top 100 Comic Book Villains of All Time List ranked Mr. Freeze as # 67.
</item 4>

<item 5>
David Henrie
Henrie guest starred in many shows such as Providence, Without a Trace, The Mullets, Judging Amy, The D.A., Jack & Bobby, NCIS, House, and Cold Case. Before his
role on Wizards of Waverly Place, he had a recurring role on That's So Raven as Cory's friend Larry. Henrie also had a recurring role on How I Met Your Mother,
where he played Ted's future son.
</item 5>

<item 6>
Robin in other media
The Dick Grayson version of Robin made his first appearance during the first season of Batman: The Animated Series (1992 -- 1995), voiced by Loren Lester. He
only made occasional appearances due to Bruce Timm's insistence that Batman worked best as a solo hero as already proven in the first two Burton films. The
second season was known as The Adventures of Batman and Robin, as per orders of the Warner Bros. executives who wished for more frequent appearances of Robin to
be made throughout the season. The Robin costume is identical to Tim Drake's Robin costume from the comics.
</item 6>

<item 7>
How I Met Your Mother
The series concerns the adventures of Ted Mosby (played by Josh Radnor) narrating the story of how he met the mother of his children. The story goes into a
flashback and starts in 2005 with a 27 - year - old Ted Mosby living in New York City and working as an architect; the narrative deals primarily with his best
friends, including the long - lasting couple Marshall Eriksen (Jason Segel) and Lily Aldrin (Alyson Hannigan), womanizing - playboy Barney Stinson (Neil Patrick
Harris), and news reporter Robin Scherbatsky (Cobie Smulders). The lives of all characters are entwined in each others. The series explores many storylines,
including a ``will they or wo n't they ''relationship between Robin and each of the two single male friends, Marshall and Lily's relationship, and the ups and
downs of the characters' careers.
</item 7>

<item 8>
Barney Stinson
Barney has three half - siblings: James (played by Wayne Brady), from his mother's side, a gay African American who is married to a man, with whom he has an
adopted son and daughter (as revealed in the season seven episode ``The Rebound Girl ''); Carly (played by Ashley Benson), a university student from his
father's side with whom Ted has a one - night stand in`` Ring Up!'', and Jerome Jr. (JJ), from his father's side, who is 11. He also has a female cousin named
Leslie, with whom he accidentally grinds in a nightclub, as seen in the episode ``Okay Awesome ''.
</item 8>

<item 9>
List of How I Met Your Mother characters
Played by Wayne Brady, James is Barney's gay African - American half - brother; they are very alike and act as each other's ``wingmen ''. This changes when
James meets Tom, his future husband. Barney tries to stop his brother from marrying but changes his mind when he learns that they are adopting a baby. James
marries Tom and they have a son named Eli. In the season 6 episode`` Cleaning House,'' James finds out his father is Sam Gibbs after he and Barney discover an
unsent letter that their mother Loretta addressed to him. At the end of ``The Rebound Girl '', it is revealed that James and Tom have adopted an infant daughter
named Sadie. In`` Coming Back'', James announces that he is getting a divorce after Tom discovered him cheating. Robin wins James' wedding ring in ``The Poker
Game ''and refuses to give it back because James has been saying that she and Barney should not get married. Barney initially stands by his brother, but then
realizes that James' selfishness is what caused his own marriage to fail.
</item 9>

<item 10>
Batman (Terry McGinnis)
However, as the Justice League Unlimited episode ``Epilogue ''reveals, Terry ultimately grows into full acceptance of his role as Batman, and somewhere along
the line discloses his secret to Dana. Despite knowing his secret, Dana shows to have accepted his double life and is willing to be with him, even if her safety
is threatened. She is also frustrated with the fact that they have been dating for years and have not married. Although it takes him some time to get over his
fears for her safety in the event that his identity is ever compromised, the episode ends with Terry planning to propose to her.
</item 10>

<item 11>
Barney Stinson
Barney Stinson is one of five main characters on How I Met Your Mother. He is a manipulative, oversexed businessman in his thirties who always wears a suit,
likes women with ``daddy issues ''and is frequently willing to offer his (sometimes hypocritical) opinion. Throughout the earlier seasons, Barney is a huge
womanizer, and has been described as a`` high - functioning sociopath'' by his best friend, Ted Mosby (Josh Radnor). Barney has a plethora of strategies and
rules designed to meet women, sleep with them, and discard them. Through several seasons of the show, four (4) of the main characters are couples, as Ted began
dating Robin Scherbatsky (Cobie Smulders) and Ted's roommate Marshall Eriksen (Jason Segel) becomes engaged and later married to Lily Aldrin (Alyson Hannigan).
This leaves Barney the only single character, and, according to Harris, Barney is ``resentful ''that the other characters have paired up. Later on, in season 5,
he dates Robin. They end up breaking up not long after, once they both realize they are making one another miserable.
</item 11>

<item 12>
Batman: Under the Red Hood
Batman: Under the Red Hood is a 2010 American animated superhero direct - to - video film produced by Warner Bros. Animation and released by Warner Home Video.
It is the eighth feature in the DC Universe Animated Original Movies series. It was released on July 27, 2010. The film stars Bruce Greenwood as Bruce Wayne /
Batman, Jensen Ackles as the Red Hood / Jason Todd, John DiMaggio as the Joker, Neil Patrick Harris as Nightwing / Dick Grayson, Jason Isaacs as Ra's al Ghul,
and Wade Williams as Black Mask. The screenplay was written by Judd Winick, who also wrote the ``Under the Hood ''run in the monthly Batman comic.
</item 12>

<item 13>
Batman Beyond
Batman Beyond (known as Batman of the Future in Latin America, Europe, Asia and Australia) is an American animated television series developed by Bruce Timm,
Paul Dini, and Alan Burnett and produced by Warner Bros. Animation in collaboration with DC Comics as a continuation of the Batman legacy. Depicting a teenaged
Batman in a futuristic Gotham City under the tutelage of an elderly Bruce Wayne, the series began airing on January 10, 1999, and ended its run on December 18,
2002. After 52 episodes spanning three seasons and one direct-to-video , the series was put on hold for the "Justice League" animated series, despite the
network having announced plans for a fourth season.
</item 13>

<item 14>
List of How I Met Your Mother characters
Played by Britney Spears; appears in ``Ten Sessions ''and`` Everything Must Go''. Abby is Stella's receptionist. Very energetic and scatterbrained, she
developed an obsessive crush on Ted while he was pursuing Stella. Barney ended up sleeping with her. It was announced Spears would appear on the show in March
2008; most critics complimented her acting in ``Ten Sessions '', with Segel noting that she improvised a few`` really good'' lines. However, her scenes in
``Everything Must Go ''were described as`` rushed and awkward'', and her character as ``silly ''. An article in Bustle ranked her top in a list of guest stars
on How I Met Your Mother.
</item 14>

<item 15>
The Lego Batman Movie
The Lego Batman Movie is a 2017 3D computer - animated superhero comedy film, produced by Warner Animation Group. It was directed by Chris McKay, and written by
Seth Grahame - Smith, Chris McKenna, Erik Sommers, Jared Stern and John Whittington, and produced by Dan Lin, Roy Lee, Phil Lord and Christopher Miller. Based
on the Lego Batman toy line, the film is an international co-production of the United States, Australia, and Denmark, and the first spin - off installment of
The Lego Movie franchise. The story focuses on the DC Comics character Batman as he attempts to overcome his greatest fear to stop The Joker's latest plan, with
Will Arnett reprising his role as Batman for the film, along with Zach Galifianakis, Michael Cera, Rosario Dawson, and Ralph Fiennes.
</item 15>

<item 16>
Batman: Arkham City
At a press conference held by Bruce Wayne to declare his opposition to Arkham City, TYGER mercenaries arrest and imprison him in Arkham City. Hugo Strange
discloses his knowledge of Wayne's dual identity as Batman before releasing him into the prison's criminal populace. While Strange prepares to commence
"Protocol 10", Wayne obtains his equipment via airdrop from Alfred Pennyworth, allowing him to become Batman. He first saves Catwoman from being executed by
Two-Face, who hopes to gain respect by murdering her. After Joker attempts to assassinate Catwoman, Batman tracks him to his hideout in the Sionis Steelmill,
believing Joker may know the truth behind Protocol 10.There, Batman learns that the unstable properties of the Titan formula are mutating in Joker's blood,
gradually killing him. Joker captures Batman and performs a blood transfusion on him, infecting him with the same fatal disease. Joker also reveals that Gotham
hospitals have been poisoned with his infected blood. Desperate to save himself and innocent citizens, Batman seeks out Mr. Freeze, who had been developing a
cure but has since been kidnapped by the Penguin.
</item 16>

<item 17>
How I Met Your Mother
Bob Saget as Future Ted Mosby (voice only, uncredited), Ted's future self, telling his children the story of how he met their mother, in the year 2030.
</item 17>

<item 18>
Two-Face
The character has been featured in various media adaptations, such as feature films, television series and video games. For example, Two - Face has been voiced
by Richard Moll in the DC animated universe, Troy Baker in the Batman: Arkham series, Billy Dee Williams in The Lego Batman Movie, and William Shatner in Batman
vs. Two - Face. His live - action portrayals include Billy Dee Williams and Tommy Lee Jones in the Batman film series, Aaron Eckhart in The Dark Knight, and
Nicholas D'Agosto in the television series Gotham. In 2009, Two - Face was ranked # 12 on IGN's list of the Top 100 Comic Book Villains of All Time.
</item 18>

<item 19>
Will Friedle
William Alan ``Will ''Friedle (born August 11, 1976) is an American actor and voice actor. He is best known for his comedic roles, most notably the
underachieving elder brother Eric Matthews on the long - running TV sitcom Boy Meets World from 1993 to 2000. More recently, he has voiced a number of animated
characters such as Terry McGinnis / Batman, the title character of Batman Beyond, and Ron Stoppable of Kim Possible. He voices Deadpool in Ultimate Spider - Man
and Star - Lord in the animated version of Guardians of the Galaxy, replacing Chris Cox. He also performed the voices of Doyle in The Secret Saturdays, Lion - O
in the rebooted ThunderCats series, and Blue Beetle on Batman: The Brave and the Bold. One of his most recent roles has been the speaking voice of Bumblebee in
the final episode of Transformers: Prime and the movie Transformers Prime Beast Hunters: Predacons Rising and in the sequel series Transformers: Robots in
Disguise, as well as in Transformers: Rescue Bots.
</item 19>

<item 20>
How I Met Your Mother
The series concerns the adventures of Ted Mosby (played by Josh Radnor) narrating the story of how he met the mother of his children. The story goes into a
flashback and starts in 2005 with a 27-year-old Ted Mosby living in New York City and working as an architect; the narrative deals primarily with his best
friends, including the long-lasting couple Marshall Eriksen (Jason Segel) and Lily Aldrin (Alyson Hannigan), womanizing-playboy Barney Stinson (Neil Patrick
Harris), and news reporter Robin Scherbatsky (Cobie Smulders). The lives of all characters are entwined in each others. The series explores many storylines,
including a "will they or won't they" relationship between Robin and each of the two single male friends, Marshall and Lily's relationship, and the ups and
downs of the characters' careers.
</item 20>
=== END ITEM id=80d37ac04af4c170 ===
