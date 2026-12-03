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

=== ITEM id=45ac720df187733d ===
Gold sentences and facts:
Sentence 0: Pakistan's estimated population as of August 25, 2017 was 207.77 million people, making it the world's fifth-most - populous country, just behind Indonesia and slightly ahead of Brazil. During 1950 -- 2011, Pakistan's urban population expanded over sevenfold, while the total population increased by over fourfold. In the past, the country's population had a relatively high growth rate that has been changed by moderate birth rates. Between 1998 - 2017, the average population growth rate stood at 2.40%.
  Fact 0.0: Pakistan's estimated population as of August 25, 2017 was 207.77 million people.
  Fact 0.1: Pakistan is the world's fifth-most-populous country.
  Fact 0.2: Pakistan is just behind Indonesia in population.
  Fact 0.3: Pakistan is slightly ahead of Brazil in population.
  Fact 0.4: During 1950-2011, Pakistan's urban population expanded over sevenfold.
  Fact 0.5: During 1950-2011, Pakistan's total population increased by over fourfold.
  Fact 0.6: In the past, Pakistan's population had a relatively high growth rate.
  Fact 0.7: Pakistan's relatively high past growth rate has been changed by moderate birth rates.
  Fact 0.8: Between 1998-2017, Pakistan's average population growth rate stood at 2.40%.
Sentence 1: Bedari, a Pakistani Urdu black and white film, was a classic melodious film of 1956.This film had an identical plot and the songs like Indian film Jagriti (1954), with replacement of some words, and music were taken directly from Jagriti as well. Rattan Kumar (Syed Nazir Ali), who had moved to Pakistan with his family, acted in Bedari also. When 'Bedari' was released in Pakistan in 1956, it too made fabulous business in the first few weeks of exhibition. However, it dawned upon the Pakistani cinemagoers that they were watching a plagiarized film. There was a mass uproar that caused public demonstrations against exhibition of the plagiarized film. The Censor Board of Pakistan immediately put a ban on this film.
  Fact 1.0: Bedari is a Pakistani Urdu black and white film.
  Fact 1.1: Bedari was a classic melodious film of 1956.
  Fact 1.2: Bedari had an identical plot to the Indian film Jagriti (1954).
  Fact 1.3: Bedari had songs like those of the Indian film Jagriti (1954), with replacement of some words.
  Fact 1.4: Bedari's music was taken directly from Jagriti.
  Fact 1.5: Rattan Kumar (Syed Nazir Ali) had moved to Pakistan with his family.
  Fact 1.6: Rattan Kumar acted in Bedari.
  Fact 1.7: Bedari was released in Pakistan in 1956.
  Fact 1.8: Bedari made fabulous business in the first few weeks of exhibition in Pakistan.
  Fact 1.9: Pakistani cinemagoers realized they were watching a plagiarized film.
  Fact 1.10: There was a mass uproar that caused public demonstrations against exhibition of the plagiarized film.
  Fact 1.11: The Censor Board of Pakistan immediately put a ban on Bedari.

Retrieved items:
<item 1>
Dila, Ethiopia
Dilla () is a market town and separate woreda in southern Ethiopia. The administrative center of the Gedeo Zone in the Southern Nations, Nationalities, and
Peoples Region (SNNPR), it is located on the main road from Addis Ababa to Nairobi. The town has a longitude and latitude of , with an elevation of 1570 meters
above sea level. It was part of Wenago woreda and is currently surrounded by Dila Zuria woreda.
</item 1>

<item 2>
Badamlı
Badamlı (also, Badamly) is a village and municipality in the Shahbuz District of Nakhchivan, Azerbaijan. It is located 14 km in the west from the district
center. Its population is busy with gardening and animal husbandry. There are secondary school, culture house, library and hospital in the village. It has a
population of 1,101. There were the ram stone sculptures of the Middle Ages in the cemetery of its territory.
</item 2>

<item 3>
Urriés
Urriés is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality had a population of 59
inhabitants.
</item 3>

<item 4>
Ethiopia
Ethiopia's population has grown from 33.5 million in 1983 to 87.9 million in 2014. The population was only about 9 million in the 19th century. The 2007
Population and Housing Census results show that the population of Ethiopia grew at an average annual rate of 2.6% between 1994 and 2007, down from 2.8% during
the period 1983–1994. Currently, the population growth rate is among the top ten countries in the world. The population is forecast to grow to over 210 million
by 2060, which would be an increase from 2011 estimates by a factor of about 2.5.
</item 4>

<item 5>
Rajasthan
In recent decades, the literacy rate of Rajasthan has increased significantly. In 1991, the state's literacy rate was only 38.55% (54.99% male and 20.44%
female). In 2001, the literacy rate increased to 60.41% (75.70% male and 43.85% female). This was the highest leap in the percentage of literacy recorded in
India (the rise in female literacy being 23%). At the Census 2011, Rajasthan had a literacy rate of 67.06% (80.51% male and 52.66% female). Although Rajasthan's
literacy rate is below the national average of 74.04% and although its female literacy rate is the lowest in the country, the state has been praised for its
efforts and achievements in raising male and female literacy rates.
</item 5>

<item 6>
Kalldrun
Kalldrun (also known as Kaldrun) is a settlement in the former Qendër municipality, Shkodër County, northern Albania. At the 2015 local government reform it
became part of the municipality Malësi e Madhe. It has a population of 554.
</item 6>

<item 7>
Bajzë
Bajzë is a small town in the former Kastrat Municipality, Shkodër County, northern Albania. At the 2015 local government reform it became part of the
municipality Malësi e Madhe. It has a population of 2,346.
</item 7>

<item 8>
Sirkanay District
Sirkanay District (Sarkani District) is situated in the central part of Kunar Province, Afghanistan. It borders Pakistan to the south. The population is 24,200
(2006). The district administrative center is the village of Serkanay () at 775 m altitude. To the north the district borders the Kunar River, which irrigates
the small part of arable land. Drought is the major problem of the people. The majority of the houses (70%) were destroyed during the wars. Many young men live
and work in Pakistan.
</item 8>

<item 9>
Elk Point, South Dakota
As of the census of 2010, there were 1,963 people, 770 households, and 505 families residing in the city. The population density was 1,443.4 inhabitants per
square mile (557.3/km2). There were 830 housing units at an average density of 610.3 per square mile (235.6/km2). The racial makeup of the city was 97.0% White,
0.3% African American, 0.6% Native American, 0.2% Asian, 0.8% from other races, and 1.2% from two or more races. Hispanic or Latino of any race were 1.5% of the
population.
</item 9>

<item 10>
Djibouti
Djibouti ( (listen) jih-BOO-tee; Afar: Yibuuti, Arabic: جيبوتي‎ Jībūtī, French: Djibouti, Somali: Jabuuti, officially the Republic of Djibouti) is a country
located in the Horn of Africa. It is bordered by Eritrea in the north, Ethiopia in the west and south, and Somalia in the southeast. The remainder of the border
is formed by the Red Sea and the Gulf of Aden at the east. Djibouti occupies a total area of 23,200 km2 (8,958 sq mi). The state of Djibouti is predominantly
inhabited by two ethnic groups, the Somali and the Afar people, the Somalis being the major ethnic group of the country.
</item 10>

<item 11>
Bedard Aspen Provincial Park
Bedard Aspen Provincial Park is a provincial park in British Columbia, Canada, located in the Cornwall Hills to the west of Cache Creek-Ashcroft in that
province's Thompson Country region. The valley of Hat Creek is to its west.
</item 11>

<item 12>
San Diego
As of the Census of 2010, there were 1,307,402 people living in the city of San Diego. That represents a population increase of just under 7% from the 1,223,400
people, 450,691 households, and 271,315 families reported in 2000. The estimated city population in 2009 was 1,306,300. The population density was 3,771.9
people per square mile (1,456.4/km2). The racial makeup of San Diego was 45.1% White, 6.7% African American, 0.6% Native American, 15.9% Asian (5.9% Filipino,
2.7% Chinese, 2.5% Vietnamese, 1.3% Indian, 1.0% Korean, 0.7% Japanese, 0.4% Laotian, 0.3% Cambodian, 0.1% Thai).
</item 12>

<item 13>
Demsa
Demsa is a Local Government Area of Adamawa State, Nigeria with headquarters located in Demsa. Demsa lies on the Benue River. Population is 180,251. It is
inhabited by ethnic groups such as the Bachama, Batta, Yandang, Bille, Mbula, Maya, Bare and fulani.
</item 13>

<item 14>
Hangrai
Hangrai is a village and union council (an administrative subdivision) of Mansehra District in the Khyber-Pakhtunkhwa province of Pakistan. It is located in the
lower Kaghan Valley and lies to the north of Balakot city in an area that was affected by the 2005 Kashmir earthquake.
</item 14>

<item 15>
Myanmar
Myanmar (myan-MAR i/miɑːnˈmɑːr/ mee-ahn-MAR, /miˈɛnmɑːr/ mee-EN-mar or /maɪˈænmɑːr/ my-AN-mar (also with the stress on first syllable); Burmese pronunciation:
[mjəmà]),[nb 1] officially the Republic of the Union of Myanmar and also known as Burma, is a sovereign state in Southeast Asia bordered by Bangladesh, India,
China, Laos and Thailand. One-third of Myanmar's total perimeter of 1,930 km (1,200 miles) forms an uninterrupted coastline along the Bay of Bengal and the
Andaman Sea. The country's 2014 census revealed a much lower population than expected, with 51 million people recorded. Myanmar is 676,578 square kilometres
(261,227 sq mi) in size. Its capital city is Naypyidaw and its largest city is Yangon (Rangoon).
</item 15>

<item 16>
Bhotewodar
Bhotewodar,one of the main cities of Lamjung District. which is identified as the gateway of East Lamjung lies in the Gandaki zone, Nepal.It was named as
Bhotewodar as there was a cave (odhar) in this place where Bhotais used to take shelter during the winter time and used to sell their goods. So,it was named as
Bhotewodar later. It has three government schools and three private boarding schools. Bhakti Namuna Higher Secondary School was established in 2024 B.S.
Students can get education up to diploma level herein. It has got all kind of facilities like electricity, transportation, communication, health and so on. The
climate is very fine to settle. It lies near the Marsyangdi river. It has Middle Marsyangdi Hydropower House. Newars are the first inhabitants of this place.
Later on people from gurung community,Brahmin community chhetri community also have settled here. At the time of the 2001 Nepal census it had a population of
5897.
</item 16>

<item 17>
La Paz Valley, Arizona
La Paz Valley is a census-designated place in La Paz County, Arizona, United States. Its population was 699 as of the 2010 census.
</item 17>

<item 18>
Demographics of Pakistan
Pakistan's estimated population as of August 25, 2017 was 207.77 million people, making it the world's fifth-most - populous country, just behind Indonesia and
slightly ahead of Brazil. During 1950 -- 2011, Pakistan's urban population expanded over sevenfold, while the total population increased by over fourfold. In
the past, the country's population had a relatively high growth rate that has been changed by moderate birth rates. Between 1998 - 2017, the average population
growth rate stood at 2.40%.
</item 18>

<item 19>
Dharwad
Dharwad is the district headquarters of Dharwad district in the state of Karnataka, India. It was merged with the city of Hubballi in 1961 to form the twin
cities of Hubballi-Dharwad. It covers an area of 200.23 km² and is located 430 km northwest of Bengaluru, on NH-48, between Bengaluru and Pune.
</item 19>

<item 20>
Dow City, Iowa
As of the census of 2010, there were 510 people, 219 households, and 137 families residing in the city. The population density was 1,593.8 inhabitants per
square mile (615.4/km2). There were 242 housing units at an average density of 756.3 per square mile (292.0/km2). The racial makeup of the city was 93.1% White,
0.2% Native American, 6.1% from other races, and 0.6% from two or more races. Hispanic or Latino of any race were 9.0% of the population.
</item 20>

<item 21>
Dubbi
Dubbi is a village located in Khairpur District, Sindh, Pakistan. It borders on the Thar Desert, adjacent to Mirwah Taluka and Nara Taluka.
</item 21>

<item 22>
Kiranipura
At the 2001 India census, Kiranipura had a population of 4941. Males constituted 51% of the population and females 49%. Kiranipura had an average literacy rate
of 74%, higher than the national average of 59.5%: male literacy is 82%, and female literacy 66%. In Kiranipura, 12% of the population were under 6 years of
age.
</item 22>

<item 23>
Bedari
Bedari, a Pakistani Urdu black and white film, was a classic melodious film of 1956.This film had an identical plot and the songs like Indian film Jagriti
(1954), with replacement of some words, and music were taken directly from Jagriti as well. Rattan Kumar (Syed Nazir Ali), who had moved to Pakistan with his
family, acted in Bedari also. When 'Bedari' was released in Pakistan in 1956, it too made fabulous business in the first few weeks of exhibition. However, it
dawned upon the Pakistani cinemagoers that they were watching a plagiarized film. There was a mass uproar that caused public demonstrations against exhibition
of the plagiarized film. The Censor Board of Pakistan immediately put a ban on this film.
</item 23>

<item 24>
Jirania
Jirania is a small town in Tripura state of India on the banks of river Saidra. It is a nagar panchayat and also the headquarters of Jirania Rural Development
Block. It is located in Sadar sub-divisions of West Tripura district. It has 3 major high schools. Its market is of great importance for the local business and
its sustainence. It lies on the National Highway 44 (Assam-Agartala Highway) of India.
</item 24>

<item 25>
Berhale (woreda)
Berahle is one of the woredas in the Afar Region of Ethiopia. Part of the Administrative Zone 2, Berahle's territory includes part of the Afar Depression. This
woreda is bordered on the south by Afdera and Abala, on the southwest by the Tigray Region, on the west by Koneba, on the north by Dallol, and on the northeast
by Eritrea. Towns in Berahle include Berhale and Tiyarabora.
</item 25>

<item 26>
Berdejo
Berdejo is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality had a population of 66
inhabitants.
</item 26>

<item 27>
Alamnagar
Alamnagar (community development block) is one of the administrative divisions of Madhepura district in the Indian state of Bihar. The block headquarters are
located at a distance of 58 km from the district headquarters, namely, Madhepura. The name of Alamnagar is named for Shah Alamgir.
</item 27>

<item 28>
Bergen, North Dakota
Bergen is a city in McHenry County, North Dakota, United States. The population was just 7 at the 2010 Census. It is part of the Minot Micropolitan Statistical
Area. Bergen was founded in 1905 and named after Bergen, Norway.
</item 28>

<item 29>
Saudi Arabia
As of 2017, the population is 33 million. The state's official language is Arabic.
</item 29>

<item 30>
Piedratajada
Piedratajada (Piedratallada or Pietallada), is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the
municipality has a population of 168 inhabitants.
</item 30>

<item 31>
Kiri Territory
Kiri Territory is an administrative region in the Mai-Ndombe District of Bandundu Province, Democratic Republic of the Congo. The headquarters is the town of
Kiri.
</item 31>

<item 32>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 32>

<item 33>
Dergajen
Dergajen (or "Derge Agen") is a Tigrayan tabia (municipality) located 19 kilometers east of Kwiha, Ethiopia. The administrative center of the tabia is located
in the village of Aragure. A weekly market is organized in Aragure. According to the 2007 census, 9524 people were living in the tabia, which results in a
population density of 68 inhabitants per square kilometer.
</item 33>

<item 34>
Darial, Pakistan
Darial is a town in the Islamabad Capital Territory of Pakistan. It is located at 33° 23' 35N 73° 19' 45E with an altitude of 494 metres (1624 feet).
</item 34>

<item 35>
Yondó
Yondó is a town and municipality in Antioquia Department, Colombia. The first settlers arrived around 10,000 BC; archaeological site. The town was founded in
1941 for lodge the, at that time, discovered Casabe oilfield's workers. The town became a municipality in 1979. It is a Magdalena river port, across a river
from Barrancabermeja, where Colombia's oldest and largest oil refinery is located.
</item 35>

<item 36>
Banna (Battagram)
Banna is a town, and one of twenty union councils in Battagram District in the Khyber Pakhtunkhwa province of Pakistan.
</item 36>

<item 37>
Sucha County
The county covers an area of . As of 2006 its total population is 82,045, out of which the population of Sucha Beskidzka is 9,726, that of Maków Podhalański is
5,738, that of Jordanów is 5,112, and the rural population is 61,469.
</item 37>

<item 38>
Adaba (woreda)
Adaba is one of the woredas in the Oromia Region of Ethiopia; it shares the name of its administrative center, Adaba. Part of the West Arsi Zone, Adaba is
bordered on the southwest by Nensebo, on the west by Dodola, on the northwest by the Shabelle River which separates it from the Gedeb Asasa, and on the east and
south by Bale Zone.
</item 38>

<item 39>
Harrisburg, South Dakota
As of the census of 2010, there were 4,089 people, 1,423 households, and 1,133 families residing in the city. The population density was 1,648.8 inhabitants per
square mile (636.6/km2). There were 1,507 housing units at an average density of 607.7 per square mile (234.6/km2). The racial makeup of the city was 96.8%
White, 0.5% African American, 0.2% Native American, 0.3% Asian, 0.2% from other races, and 2.0% from two or more races. Hispanic or Latino of any race were 1.3%
of the population.
</item 39>

<item 40>
Attabad
Attabad (), also spelt Atabad, is a town in the Gilgit-Baltistan region of northern Pakistan. It is located at 36°19'0N 74°48'0E with an altitude of 2559 metres
(8398 feet), and is famous as home of the Attabad Lake.
</item 40>

<item 41>
Sandasar
Sandasar is a village and union council (an administrative subdivision) of Mansehra District in the Khyber Pakhtunkhwa Province of Pakistan. It is located in
the south of the district and lies to the west of the district capital Mansehra.
</item 41>

<item 42>
Dobjoi
Dobjoi is a village in the Tibet Autonomous Region of China north east of Shigatse. It lies at an altitude of 4,410 metres (14,471 feet).
</item 42>

<item 43>
Sang Divar
Sang Divar (, also Romanized as Sang Dīvār; also known as Sangetown, Sangīfān, and Sangyufan) is a village in Hezarmasjed Rural District, in the Central
District of Kalat County, Razavi Khorasan Province, Iran. At the 2006 census, its population was 220, in 50 families.
</item 43>

<item 44>
Ambelau
Ambelau or Ambalau is a volcanic island in the Banda Sea within Maluku Islands of Indonesia. The island forms an administrative district () which is part of the
South Buru Regency () of Maluku province (), Indonesia. It has a land area of 201.7 km, and had a population of 6,846 at the 2010 Census. The administrative
center is Wailua, a settlement located at the south of the island. About half of the island's population is composed of indigenous Ambelau people who speak
Ambelau language; the other half are mostly immigrants from the nearby Maluku Islands and Java.
</item 44>

<item 45>
Jaʿār
Jaar (Arabic: جعار "Jaʿār") is a small town and capital of Khanfir District in south-western Yemen. One of the largest settlements in the Abyan Governorate, it
is located in the south of the Abyan Governorate to the north of Al Kawd and the regional capital of Zinjibar. The town is located about 2 kilometres east of
the right bank of the Wadi Bana.
</item 45>

<item 46>
Israel
The population of Israel was estimated in 2017 to be 8,777,580 people, of whom 74.7% were Jewish, 20.8% Arab and 4.5% others.
</item 46>

<item 47>
Gadsden, Arizona
Gadsden is a census-designated place (CDP) in Yuma County, Arizona, United States. The population was 953 at the 2000 census. It is part of the Yuma
Metropolitan Statistical Area.
</item 47>

<item 48>
Seria, Belait
Seria is a mukim in the Belait District of Brunei. It is about 169 square kilometres in size. It is located in the north-west of the Belait District, bordering
the South China Sea to the north, Mukim Liang to the east, Mukim Labi to the south-east, Mukim Kuala Balai to the south and Mukim Kuala Belait to the west. It
has over 27,000 residents made up of various races, including Malays and Chinese. There is also a Nepalese community in Seria, made up of members of the British
Army's Brigade of Gurkhas. The British Army occupies two camps in Seria since the 1960s, known as the Medicina Lines and the Tuker Lines. As of March 2007, the
"Penghulu" of "Mukim" Seria is Awang Haji Jamail bin Haji Linap who was elected to the office on 12 March 2006.
</item 48>

<item 49>
Baljev Dol
Baljev Dol is a village in the municipality of Dimitrovgrad, Serbia. According to the 2002 census, the village has a population of 8 people. The village was
larger until the unrest in the area following the dissolution of Yugoslavia forced many relations of big-serving tennis ace Ivo Karlović to flee the area.
</item 49>

<item 50>
Bordalba
Bordalba is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 92
inhabitants.
</item 50>
=== END ITEM id=45ac720df187733d ===

=== ITEM id=e4a0e5ad08cd9fe5 ===
Gold sentences and facts:
Sentence 0: Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
  Fact 0.0: Martin Luther made harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints.
  Fact 0.1: Theologians appear to agree that Martin Luther adhered to the Marian decrees of the ecumenical councils.
  Fact 0.2: Theologians appear to agree that Martin Luther adhered to the dogmas of the church.
  Fact 0.3: Martin Luther held fast to the belief that Mary was a perpetual virgin.
  Fact 0.4: Martin Luther held fast to the belief that Mary was the Theotokos or Mother of God.
  Fact 0.5: Special attention is given to the assertion that Martin Luther was a firm adherent of the Immaculate Conception view.
  Fact 0.6: Martin Luther was a firm adherent of the Immaculate Conception view some three hundred years before its dogmatization.
  Fact 0.7: The Immaculate Conception was dogmatized by Pope Pius IX in 1854.
  Fact 0.8: Others maintain that Martin Luther in later years changed his position on the Immaculate Conception.
  Fact 0.9: The Immaculate Conception was undefined in the Church at that time.
  Fact 0.10: Martin Luther maintained the sinlessness of Mary throughout her life.
  Fact 0.11: Early in his life, for Martin Luther the Assumption of Mary was an understood fact.
  Fact 0.12: Martin Luther later stated that the Bible did not say anything about the Assumption of Mary.
  Fact 0.13: Martin Luther stopped celebrating the feast of the Assumption.
  Fact 0.14: Martin Luther believed that Mary and the saints live on after death.
  Fact 0.15: Throughout his career as a priest-professor-reformer, Martin Luther preached about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics.
  Fact 0.16: Martin Luther argued about the veneration of Mary throughout his career.
  Fact 0.17: Martin Luther taught about the veneration of Mary throughout his career.
  Fact 0.18: Martin Luther's views on Mary are intimately linked to his Christocentric theology.
  Fact 0.19: Martin Luther's views on Mary have consequences for liturgy and piety.
  Fact 0.20: Martin Luther revered Mary.
  Fact 0.21: Martin Luther criticized the "Papists" for blurring the line between high admiration of the grace of God in a human being and religious service given to another creature.
  Fact 0.22: Martin Luther considered the Roman Catholic practice of celebrating saints' days to be idolatry.
  Fact 0.23: Martin Luther considered the Roman Catholic practice of making intercessory requests to Mary and other departed saints to be idolatry.
  Fact 0.24: Martin Luther's final thoughts on Marian devotion and veneration are preserved in a sermon.
  Fact 0.25: The sermon was preached at Wittenberg only a month before Martin Luther's death.
Sentence 1: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 1.0: There had been significant earlier attempts to reform the Catholic Church before Luther.
  Fact 1.1: Jan Hus, Peter Waldo, and John Wycliffe made earlier attempts to reform the Catholic Church.
  Fact 1.2: Martin Luther is widely acknowledged to have started the Reformation.
  Fact 1.3: Martin Luther started the Reformation with the Ninety-five Theses.
  Fact 1.4: Martin Luther began by criticising the sale of indulgences.
  Fact 1.5: Martin Luther insisted that the Pope had no authority over purgatory.
  Fact 1.6: Martin Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 1.7: The Protestant Reformation came to incorporate doctrinal changes such as complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 1.8: The Protestant Reformation came to incorporate the belief that faith in Jesus, not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 1.9: The core motivation behind the Reformation's doctrinal changes was theological.
  Fact 1.10: Many other factors played a part in the Reformation.
  Fact 1.11: The rise of nationalism was a factor in the Reformation.
  Fact 1.12: The Western Schism eroded loyalty to the Papacy.
  Fact 1.13: The perceived corruption of the Roman Curia was a factor in the Reformation.
  Fact 1.14: The impact of humanism was a factor in the Reformation.
  Fact 1.15: The new learning of the Renaissance questioned much traditional thought.
Sentence 2: Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
  Fact 2.0: Wittenberg is a district in the east of Saxony-Anhalt, Germany.
  Fact 2.1: Anhalt-Bitterfeld is a neighboring district of Wittenberg.
  Fact 2.2: Dessau-Roßlau is a neighboring district-free city of Wittenberg.
  Fact 2.3: Potsdam-Mittelmark is a neighboring district of Wittenberg in Brandenburg.
  Fact 2.4: Teltow-Fläming is a neighboring district of Wittenberg in Brandenburg.
  Fact 2.5: Elbe-Elster is a neighboring district of Wittenberg in Brandenburg.
  Fact 2.6: Nordsachsen is a neighboring district of Wittenberg in the Free State of Saxony.
  Fact 2.7: The neighboring districts are listed clockwise from the west.
Sentence 3: The Blessed Bernhard Lichtenberg (3 December 1875 – 5 November 1943) was a German Roman Catholic priest and theologian, who died while in the custody of forces of the Third Reich. He has been awarded the title of Righteous among the Nations and has been beatified by the Catholic Church.
  Fact 3.0: Bernhard Lichtenberg lived from 3 December 1875 to 5 November 1943.
  Fact 3.1: Bernhard Lichtenberg was a German Roman Catholic priest.
  Fact 3.2: Bernhard Lichtenberg was a German Roman Catholic theologian.
  Fact 3.3: Bernhard Lichtenberg died while in the custody of forces of the Third Reich.
  Fact 3.4: Bernhard Lichtenberg has been awarded the title of Righteous among the Nations.
  Fact 3.5: Bernhard Lichtenberg has been beatified by the Catholic Church.

Retrieved items:
<item 1>
Edgar Lorch
Born in Switzerland, Lorch emigrated with his family to the United States in 1917 and became a citizen in 1932. He joined the faculty of Columbia University in
1935 and retired in 1976, although he continued to write and lecture as professor emeritus. For his reminiscences of Szeged, Edgar R. Lorch posthumously
received in 1994 the Lester R. Ford Award, with Reuben Hersh as editor.
</item 1>

<item 2>
Reicholzheim
Reicholzheim is a town in Baden-Württemberg in Germany. It is located in the Tauber valley at the foothills of the Odenwald and the quiet forests of the
Spessart on the banks of the Tauber river near the mouth of the Tauber into the Main river. Reicholzheim had 1,450 inhabitants in 2003.
</item 2>

<item 3>
San Pietro in Montorio
The Church of San Pietro in Montorio was built on the site of an earlier 9th-century church dedicated to Saint Peter on Rome's Janiculum hill. It serves as a
shrine, marking the supposed site of St. Peter's crucifixion.
</item 3>

<item 4>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 4>

<item 5>
Hölderlinturm
The Hölderlinturm (English: Hölderlin Tower) is a building located in Tübingen, Germany that served as the place of residence and death in the final years of
poet Friedrich Hölderlin. He lived there from May 3, 1807 until his death in 1843. The building is located on the Neckar riverfront and is one of the most
popularly known sites in Tübingen.
</item 5>

<item 6>
Bernhard Lichtenberg
The Blessed Bernhard Lichtenberg (3 December 1875 – 5 November 1943) was a German Roman Catholic priest and theologian, who died while in the custody of forces
of the Third Reich. He has been awarded the title of Righteous among the Nations and has been beatified by the Catholic Church.
</item 6>

<item 7>
Ambroise-Marie Carré
Both before and after the war, he preached many sermons and participated in conferences in France and abroad (especially in the Netherlands, Switzerland, Italy,
and Belgium). He preached the Lenten sermons many times at Notre Dame de Paris, and in 1964, Paul VI called him to present spiritual exercises at the Vatican.
He was elected to the Académie française on 26 June 1975, replacing Jean Cardinal Daniélou, a post he held until his death on 15 January 2004 at Ancourt, in
France.
</item 7>

<item 8>
WLUJ
WLUJ is a Christian radio station licensed to Springfield, Illinois, broadcasting on 89.7 MHz FM. The station is owned by Cornerstone Community Radio.
</item 8>

<item 9>
Teufelsbäder
The Teufelsbäder ("Devil's Baths") is the name of a moor landscape near Osterode am Harz in the Harz Mountains of central Germany. It lies within the nature
reserve of the same name southeast of Augustental on the B 243 federal road.
</item 9>

<item 10>
Anthony Maria Zaccaria
Saint Anthony Maria Zaccaria (Italian: Antonio Maria Zaccaria) (1502 – 5 July 1539) was an early leader of the Counter Reformation, the founder of religious
orders (Barnabites) and a promoter of the devotion to the Passion of Christ, the Eucharist and the renewal of the religious life among the lay people. His feast
day is celebrated on 5 July.
</item 10>

<item 11>
Isenburg-Arnfels
Isenburg-Arnfels was the name of a state of the Holy Roman Empire, located in the Bad Hönningen area in modern Rhineland-Palatinate, Germany.
</item 11>

<item 12>
Wittenberg (district)
Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of
Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
</item 12>

<item 13>
Mariánská Týnice
Mariánská Týnice is a former pilgrimage destination in Bohemia, now the Czech Republic, with the Baroque Church of the Annunciation and the Cistercian Provost
Office built by Jan Santini Aichel in the 18th century.
</item 13>

<item 14>
Lisberg
Lisberg is a community in Bavaria, Germany. It is in the Upper Franconian district of Bamberg and a member of the administrative community
("Verwaltungsgemeinschaft") of Lisberg, lying in the Steigerwald (forest).
</item 14>

<item 15>
Albert Eichhorn
Karl Albert August Ludwig Eichhorn (1 October 1856, Garlstorf – 3 August 1926, Braunschweig) was a German Protestant theologian. He was the author of "Das
Abendmahl im Neuen Testament" and one of the founders of the history of religions school, an approach that sought to understand all religions, including
Christianity and Judaism, as socio-cultural phenomena that developed in comparable ways. His pioneering work on the role of the contemporary needs, beliefs, and
culture that shaped the New Testament reports of the Last Supper argued that this early Christian sacramental meal reflected the influence of Near Eastern
gnostic ideas.
</item 15>

<item 16>
Verdun
Verdun was part of the middle kingdom of Lotharingia, and in 1374 it became a free imperial city of the Holy Roman Empire. The Bishopric of Verdun formed
together with Tull (Toul) and Metz the Three Bishoprics, which were annexed by France in 1552 (recognized in 1648 by the Peace of Westphalia).
</item 16>

<item 17>
Katharina von Bora
Katharina von Bora (; 29 January 1499 – 20 December 1552), after her wedding Katharina Luther, also referred to as "die Lutherin" ("the Lutheress"), was the
wife of Martin Luther, German reformer and a seminal figure of the Protestant Reformation. Beyond what is found in the writings of Luther and some of his
contemporaries, little is known about her. Despite this, Katharina is often considered one of the most important participants in the Reformation because of her
role in helping to define Protestant family life and setting the tone for clergy marriages.
</item 17>

<item 18>
Belprahon
Belprahon is a municipality in the Jura bernois administrative district in the canton of Bern in Switzerland. It is located in the French-speaking part of the
canton in the Jura mountains.
</item 18>

<item 19>
Heresy
Within six years of the official criminalization of heresy by the Emperor, the first Christian heretic to be executed, Priscillian, was condemned in 386 by
Roman secular officials for sorcery, and put to death with four or five followers. However, his accusers were excommunicated both by Ambrose of Milan and Pope
Siricius, who opposed Priscillian's heresy, but "believed capital punishment to be inappropriate at best and usually unequivocally evil". For some years after
the Reformation, Protestant churches were also known to execute those they considered heretics, including Catholics. The last known heretic executed by sentence
of the Roman Catholic Church was Spanish schoolmaster Cayetano Ripoll in 1826. The number of people executed as heretics under the authority of the various
"ecclesiastical authorities"[note 1] is not known.[note 2] One of the first examples of the word as translated from the Nag Hammadi's Apocalypse of Peter was"
they will cleave to the name of a dead man thinking that they will become pure.
</item 19>

<item 20>
Henry Scott Holland
While at St Paul's Cathedral Holland delivered a sermon in May 1910 following the death of King Edward VII, titled Death the King of Terrors, in which he
explores the natural but seemingly contradictory responses to death: the fear of the unexplained and the belief in continuity. It is from his discussion of the
latter that perhaps his best - known writing, Death is nothing at all, is drawn:
</item 20>

<item 21>
Cathedral of Saint Mary of the Immaculate Conception (Lafayette, Indiana)
The Cathedral of Saint Mary of the Immaculate Conception is the cathedral of the Roman Catholic Diocese of Lafayette in Indiana. It is located at 1207 Columbia
Street in Lafayette, Indiana. It is also a contributing property in the St. Mary Historic District.
</item 21>

<item 22>
Ludwig von Lahnstein
Ludwig von Lahnstein is a fictional character of the German soap opera "Verbotene Liebe (Forbidden Love)". The character is played by actor Krystian Martinek.
He appeared from 22 December 2009 to the character's death on 23 April 2013.
</item 22>

<item 23>
André Lichtenberger
André Lichtenberger (29 November 1870, Strasbourg – 23 March 1940, Paris) was a French novelist and sociologist. He held a Doctor of Letters in history. He was
the son of theologian Frédéric Auguste Lichtenberger.
</item 23>

<item 24>
Reformation
Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe --
Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences,
insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The
Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola
scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these
changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the
perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
</item 24>

<item 25>
Mary, mother of Jesus
Protestants in general reject the veneration and invocation of the Saints.:1174 Protestants typically hold that Mary was the mother of Jesus, but was an
ordinary woman devoted to God. Therefore, there is virtually no Marian veneration, Marian feasts, Marian pilgrimages, Marian art, Marian music or Marian
spirituality in today's Protestant communities. Within these views, Roman Catholic beliefs and practices are at times rejected, e.g., theologian Karl Barth
wrote that "the heresy of the Catholic Church is its Mariology".
</item 25>

<item 26>
Battle of Höchst
The Battle of Höchst (20 June 1622) was fought between a combined Catholic League army led by Johan Tzerclaes, Count of Tilly and Gonzalo Fernández de Córdoba
and a Protestant army commanded by Christian the Younger, Duke of Brunswick-Lüneburg, close to the town of Höchst, today a suburb of the city of Frankfurt am
Main. The result was a one-sided Catholic League victory. . The action occurred during the Thirty Years' War.
</item 26>

<item 27>
Roman Catholic Archdiocese of Washington
Archdiocese of Washington Archidioecesis Vashingtonensis Location Country United States Territory District of Columbia plus counties of Montgomery, Prince
George's, St. Mary's, Calvert, and Charles in Maryland Ecclesiastical province Washington Statistics Area 2,104 sq mi (5,450 km) Population - Total - Catholics
(as of 2014) 2,867,377 630,823 (22.0%) Parishes 139 Information Denomination Roman Catholic Rite Roman Rite Established November 15, 1947 (70 years ago)
Cathedral Cathedral of St. Matthew the Apostle Patron saint St. Matthew Current leadership Pope Francis Metropolital Archbishop Cardinal Donald Wuerl Auxiliary
Bishops Mario E. Dorsonville Roy Edward Campbell Emeritus Bishops Theodore Edgar Cardinal McCarrick Francisco González Valer Website www.adw.org
</item 27>

<item 28>
Wiehre
Wiehre (preceded in German with the definite article "die:" ""die Wiehre"") is a residential district at the edge of Freiburg im Breisgau, located southwards
and across the River Dreisam from the Old City. It is a desirable district, with comparatively quiet streets and many well-preserved commercial and residential
buildings dating from the 18th century and earlier. Housing there is expensive relative to the rest of the city. The Wiehre is bordered on the west by the
Rheintalbahn Karlsruhe-Basel, on the north by the Dreisam, on the east by the Waldsee (another district of Freiburg), and on the south by a wood known as the
Sternwald am Bromberg and the village of Günterstal (which also belongs to Freiburg). The Günterstal Landstrasse, which begins at the St. Martin's Gate in the
ancient town wall, bisects the Wiehre.
</item 28>

<item 29>
Henry Bedel
Bedel was a native of Oxfordshire. One Henry Bedel took the degree of B.A. at Corpus Christi College, Oxford, on 13 February 1555-6, and M.A. 1566 (Wood, "Fasti
Oxon". (Bliss), i. 146, 172). Wood is not certain, but it seems probable from the dates, that this graduate was identical with the preacher of the same name.
Bedel was collated to the rectorship of St. Pancras, Soper Lane, on 4 October 1561, and preferred to the vicarship of Christ Church, London, on 28 January 1567.
The latter living he resigned in 1576 (Newcourt, '"Rep".' i. 320, 519). While vicar of Christ Church he preached "a sermon exhorting to pity of the poor, which
treatise may well be called the mouth of the poor". It was delivered on 15 November 1571 and published in 1573. Waterland praises it as "learned and elaborate".
This is his only extant work, although Wood says that he was the author of other sermons.
</item 29>

<item 30>
Zhejiang
The rapid development of religions in Zhejiang has driven the local committee of ethnic and religious affairs to enact measures to rationalise them in 2014,
variously named "Three Rectifications and One Demolition" operations or "Special Treatment Work on Illegally Constructed Sites of Religious and Folk Religion
Activities" according to the locality. These regulations have led to cases of demolition of churches and folk religion temples, or the removal of crosses from
churches' roofs and spires. An exemplary case was that of the Sanjiang Church.
</item 30>

<item 31>
Mechtilde of the Blessed Sacrament
Mechtilde of the Blessed Sacrament (birth name Catherine de Bar, 31 December 1614 – 6 April 1698), was born at Saint-Dié, Lorraine in northeastern France.
</item 31>

<item 32>
Radulphe
Radulphe (also spelled Radulph, Rodolphe, etc.) was a French monk who, without permission from his superiors, left his monastery in France and travelled to the
Rhine Valley during the Second Crusade (1147–49) where he preached "that the Jews should be slain as the enemies of the Christian religion."
</item 32>

<item 33>
Joseph Lalor
Joseph Lalor (1811 – 18 August 1886) was a pioneering Irish mental health administrator and a reforming superintendent of the Richmond District Asylum for 29
years (1857–1886).
</item 33>

<item 34>
Beringer's Lying Stones
Beringer's Lying Stones ("Lügensteine") are pieces of limestone carved into the shape of various animals, discovered in 1725 by Professor Johann Bartholomeus
Adam Beringer, Dean of the Faculty of Medicine at the University of Würzburg. Beringer believed them to be fossils, and because some of them also bore the name
of God in Hebrew, suggested that they might be of divine origin. In fact, he was the victim of a hoax, perpetrated on him by his colleagues ex-Jesuit J. Ignatz
Roderick, Professor of Geography and Mathematics, and Johann Georg von Eckhart, privy counselor and university librarian. Upon discovering the truth, Beringer
took his hoaxers to court, and the scandal that followed left all three of them in disgrace.
</item 34>

<item 35>
Marc H. Ellis
Marc H. Ellis (born 1952) is an American author, liberation theologian, and a retired University Professor of Jewish Studies, Professor of History and Director
of the Center for Jewish Studies at Baylor University. He is currently visiting professor of several international universities, including the University of
Innsbruck, Austria and the United Nations University for Peace, Costa Rica.
</item 35>

<item 36>
Anthony of Padua
Saint Anthony of Padua (Portuguese: Santo António de Lisboa), born Fernando Martins de Bulhões (15 August 1195 -- 13 June 1231), also known as Anthony of
Lisbon, was a Portuguese Catholic priest and friar of the Franciscan Order. He was born and raised by a wealthy family in Lisbon, Portugal, and died in Padua,
Italy. Noted by his contemporaries for his powerful preaching, expert knowledge of scripture, and undying love and devotion to the poor and the sick, he was one
of the most quickly canonized saints in church history. He was proclaimed a Doctor of the Church on 16 January 1946. He is also the patron saint of lost things.
</item 36>

<item 37>
Church of St. Leodegar (Lucerne)
The Church of St. Leodegar (German: St. Leodegar im Hof or Hofkirche St. Leodegar) is a Roman Catholic church in the city of Lucerne, Switzerland. It was built
in parts from 1633 to 1639 on the foundation of the Roman basilica which had burnt in 1633. This church was one of the few built north of the Alps during the
Thirty Years War and one of the largest art history rich churches of the German late renaissance period.
</item 37>

<item 38>
Isenburg-Wied
Isenburg-Wied was the name of a state of the Holy Roman Empire, based around Neuwied in modern Rhineland-Palatinate, Germany. It was renamed from
Isenburg-Braunsberg in 1388, and was superseded by Wied in 1462.
</item 38>

<item 39>
Protestantism
During the Reformation, the term was hardly used outside of the German politics. The word evangelical (German: evangelisch), which refers to the gospel, was
much more widely used for those involved in the religious movement. Nowadays, this word is still preferred among some of the historical Protestant
denominations, above all the ones in the German-speaking area such as the EKD. The German word evangelisch means Protestant, and is different from the German
evangelikal, which refers to churches shaped by Evangelicalism. The English word evangelical usually refers to Evangelical Protestant churches, and therefore
not to Protestantism as a whole. It traces its roots back to the Puritans in England, where Evangelicalism originated, and then was brought to the United
States. The word reformatorisch is used as an alternative for evangelisch in German, and is different from English reformed (German: reformiert), which refers
to churches shaped by ideas of John Calvin, Huldrych Zwingli and other Reformed theologians.
</item 39>

<item 40>
Mary, mother of Jesus
Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther
adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos
or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by
Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at
that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary
was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief
that Mary and the saints do live on after death.
</item 40>

<item 41>
Mary, mother of Jesus
Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught,
and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his
Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between
high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic
practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts
on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
</item 41>

<item 42>
Darlington United Methodist Church
Darlington United Methodist Church is located in Darlington, Maryland. It is a pre Civil War structure, built in 1852, with white siding, large windows, and
many historically original architecture. It is a church within the Baltimore Washington Conference of the United Methodist Church. It is also one of two
churches part of the Darlington Methodist Charge, the other being Dublin United Methodist Church in Street, Maryland. Prior to July 2014, the church shared
pastors with Rock Run United Methodist Church, located in nearby Level, Maryland. There was a third sister church, Thomas Run Church which closed its doors in
1945.
</item 42>

<item 43>
Brendlorenzen
Brendlorenzen is a suburb of the town of Bad Neustadt an der Saale in the district of Unterfranken in Bavaria, Germany. The village is stretching along a single
main street for more than two kilometers. Its length is due to the growing together of originally two separate villages called Brend and Lorenzen. The latter
name is derived from the chapel of the same name, which is dedicated to Saint Lawrence (Lorenzo). Brend comes from the tributary of the same name, in whose
valley the place is located. Brendlorenzen has approximately 4500 residents with several new housing development sites spreading onto the surrounding farm land.
</item 43>

<item 44>
Dutch Republic
During the Republic, any person who wished to hold public office had to conform to the Reformed Church and take an oath to this effect. The extent to which
different religions or denominations were persecuted depended much on the time period and regional or city leaders. In the beginning, this was especially
focused on Roman Catholics, being the religion of the enemy. In 17th-century Leiden, for instance, people opening their homes to services could be fined 200
guilders (a year's wage for a skilled tradesman) and banned from the city. Throughout this, however, personal freedom of religion existed and was one factor –
along with economic reasons – in causing large immigration of religious refugees from other parts of Europe.
</item 44>

<item 45>
Claus von Stauffenberg
The ancestral castle of the nobility was the last part of the title, which was Schenk Graf von Stauffenberg and used as part of the name. The Stauffenberg
family is one of the oldest and most distinguished aristocratic Catholic families of southern Germany. Among his maternal Protestant ancestors were several
famous Prussians, including Field Marshal August von Gneisenau.On 11 November 1919, a new constitutional law, as part of the Weimar Republic, abolished the
privileges of nobility. Article 109 also stated, "Legal privileges or disadvantages based on birth or social standing are to be abolished. Noble titles form
part of the name only; noble titles may not be granted any more."
</item 45>

<item 46>
Protestantism
In European countries which were most profoundly influenced by the Reformation, Protestantism still remains the most practiced religion. These include the
Nordic countries and the United Kingdom. In other historical Protestant strongholds such as Germany, the Netherlands, Switzerland, Latvia, Estonia and Hungary,
it remains one of the most popular religions. Although Czech Republic was the site of one of the most significant pre-reformation movements, there are only few
Protestant adherents; mainly due to historical reasons like persecution of Protestants by the Catholic Habsburgs, restrictions during the Communist rule, and
also the ongoing secularization. Over the last several decades, religious practice has been declining as secularization has increased. According to a 2012 study
about Religiosity in the European Union in 2012 by Eurobarometer, Protestants made up 12% of the EU population. According to Pew Research Center, Protestants
constituted nearly one fifth (or 17.8%) of the continent's Christian population in 2010. Clarke and Beyer estimate that Protestants constituted 15% of all
Europeans in 2009, while Noll claims that less than 12% of them lived in Europe in 2010.
</item 46>

<item 47>
Germany
In 2011, 33% of Germans were not members of officially recognised religious associations with special status. Irreligion in Germany is strongest in the former
East Germany, which used to be predominantly Protestant before state atheism, and major metropolitan areas.A 2017 estimate even shows that 37.0% of the German
population were nonconfessional.Islam is the second largest religion in the country. In the 2011 census, 1.9% of the census population (1.52 million people)
gave their religion as Islam, but this figure is deemed unreliable because a disproportionate number of adherents of this religion (and other religions, such as
Judaism) are likely to have made use of their right not to answer the question. Figures from Religionswissenschaftlicher Medien- und Informationsdienst suggest
a figure of 4.4 to 4.7 million (around 5.5% of the population) in 2015. A study conducted by the Federal Office for Migration and Refugees found that between
2011 and 2015 the Muslim population rose by 1.2 million people, mostly due to immigration.
</item 47>

<item 48>
Jakob Rem
Jakob Rem (June 1546 - 12 October 1618) was an Austrian member of the Society of Jesus, a Catholic evangelical organization, and an early member of the
Congregation of Marian Fathers. He introduced the phrase "Mater admirablis" into the litany.
</item 48>

<item 49>
Medardo Joseph Mazombwe
Medardo Joseph Mazombwe (24 September 1931 – 29 August 2013) was a Cardinal of the Catholic Church. He was the former Archbishop of the Roman Catholic
Archdiocese of Lusaka (1996–2006) and Bishop of the Roman Catholic Diocese of Chipata (1970–1996).
</item 49>

<item 50>
Pope Paul VI
Upon his election to the papacy, Montini took the pontifical name Paul VI (the first to take the name "Paul" since 1605) to indicate a renewed worldwide mission
to spread the message of Christ, following the example of Apostle St. Paul.[citation needed] He re-convened the Second Vatican Council, which was automatically
closed with the death of John XXIII, and gave it priority and direction. After the council had concluded its work, Paul VI took charge of the interpretation and
implementation of its mandates, often walking a thin line between the conflicting expectations of various groups within Catholicism. The magnitude and depth of
the reforms affecting all fields of Church life during his pontificate exceeded similar reform policies of his predecessors and successors. Paul VI was a Marian
devotee, speaking repeatedly to Marian congresses and mariological meetings, visiting Marian shrines and issuing three Marian encyclicals. Following his famous
predecessor Saint Ambrose of Milan, he named Mary as the Mother of the Church during the Second Vatican Council. Paul VI sought dialogue with the world, with
other Christians, other religions, and atheists, excluding nobody.
</item 50>
=== END ITEM id=e4a0e5ad08cd9fe5 ===

=== ITEM id=141a8ebe404b988a ===
Gold sentences and facts:
Sentence 0: Violante is an oil painting attributed to Titian, dated to around 1515 and now held at the Kunsthistorisches Museum in Vienna.
  Fact 0.0: Violante is an oil painting attributed to Titian.
  Fact 0.1: Violante is dated to around 1515.
  Fact 0.2: Violante is now held at the Kunsthistorisches Museum in Vienna.
Sentence 1: The Martyrdom of Saint Lawrence is a 1558 painting by Titian, now in the church of I Gesuiti in Venice. It so impressed Philip II of Spain that he commissioned a second version in 1567 for the basilica at El Escorial.
  Fact 1.0: The Martyrdom of Saint Lawrence is a 1558 painting by Titian.
  Fact 1.1: The Martyrdom of Saint Lawrence is now in the church of I Gesuiti in Venice.
  Fact 1.2: The Martyrdom of Saint Lawrence impressed Philip II of Spain so much that he commissioned a second version.
  Fact 1.3: Philip II of Spain commissioned the second version in 1567.
  Fact 1.4: The second version was made for the basilica at El Escorial.
Sentence 2: Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice on 11 October. His journal was specifically concerned with the funeral and the abused state of the late pontiff's corpse. Roncalli left Venice for the conclave in Rome well aware that he was papabile,[b] and after eleven ballots, was elected to succeed the late Pius XII, so it came as no surprise to him, though he had arrived at the Vatican with a return train ticket to Venice.[citation needed]
  Fact 2.0: Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice on 11 October.
  Fact 2.1: Roncalli's journal was specifically concerned with the funeral.
  Fact 2.2: Roncalli's journal was concerned with the abused state of the late pontiff's corpse.
  Fact 2.3: Roncalli left Venice for the conclave in Rome well aware that he was papabile.
  Fact 2.4: Roncalli was elected to succeed the late Pius XII after eleven ballots.
  Fact 2.5: Roncalli's election came as no surprise to him.
  Fact 2.6: Roncalli arrived at the Vatican with a return train ticket to Venice.

Retrieved items:
<item 1>
Pope John XXIII
Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice on 11 October. His journal was
specifically concerned with the funeral and the abused state of the late pontiff's corpse. Roncalli left Venice for the conclave in Rome well aware that he was
papabile,[b] and after eleven ballots, was elected to succeed the late Pius XII, so it came as no surprise to him, though he had arrived at the Vatican with a
return train ticket to Venice.[citation needed]
</item 1>

<item 2>
Rondanini Pietà
The Rondanini Pietà is a marble sculpture that Michelangelo worked on from 1552 until the last days of his life, in 1564. Several sources indicate that there
were actually three versions, with this one being the last. The name Rondanini refers to the fact that the sculpture stood for centuries in the courtyard at the
Palazzo Rondanini in Rome. Certain sources point out that biographer Giorgio Vasari had referred to this Pietà in 1550, suggesting that the first version may
already have been underway at that time. The work is now in the Museum of Rondanini Pietà of Sforza Castle in Milan.
</item 2>

<item 3>
Holy Allegory
The Holy Allegory is a painting by the Italian Renaissance master Giovanni Bellini, dating from c. 1490 to 1500. It is in the Uffizi gallery in Florence, Italy.
</item 3>

<item 4>
Pope John XXIII
In February 1939, he received news from his sisters that his mother was dying. On 10 February 1939, Pope Pius XI died. Roncalli was unable to see his mother for
the end as the death of a pontiff meant that he would have to stay at his post until the election of a new pontiff. Unfortunately, she died on 20 February 1939,
during the nine days of mourning for the late Pius XI. He was sent a letter by Cardinal Eugenio Pacelli, and Roncalli later recalled that it was probably the
last letter Pacelli sent until his election as Pope Pius XII on 2 March 1939. Roncalli expressed happiness that Pacelli was elected, and, on radio, listened to
the coronation of the new pontiff.
</item 4>

<item 5>
Giovanni Gioseffo dal Sole
Giovanni Gioseffo dal Sole (10 December 1654 – 22 July 1719) was an Italian painter and engraver from Bologna, active in the late-Baroque period. Upon the death
of Carlo Cignani, Gioseffo dal Sole became among the most prominent painters in Bologna, described as the "Guido Moderno".
</item 5>

<item 6>
Alessandro Zezzos
He studied under Giacomo Favretto, Alessandro Milesi, and Luigi Nono at the Academy of Fine Arts in his native Venice. In 1873, he exhibited in Venice: "Né
sposo né figlio" and "Scena famigliare". In 1877 at Paris, "Les saltimbanques" and "Les pingeons de Saint Marc". He was active as a painter in Venice. Among his
watercolors are "Le rondini", exhibited at 1880 at Turin; "Una calle", exhibited at the 1891 Mostra Triennale of the Brera Academy. In 1881 at Milan, displayed
the paintings: "Mercante di ventagli"; "At the Predica", "Half-figure of a Girl"; and "Popolana". In 1883 in Rome, exhibited: "The Lovers". He painted "Love
Letter", "Una fuga nel 1700"; and "The Dockside of San Marco".
</item 6>

<item 7>
Roncalli High School (Indiana)
Roncalli High School is a Catholic high school located in Indianapolis, Indiana. It is located on the south side of Indianapolis and run by the Roman Catholic
Archdiocese of Indianapolis. Roncalli is named for Pope John XXIII, Angelo Giuseppe Roncalli.
</item 7>

<item 8>
Madonna of the Small Trees
The Madonna of the Small Trees (Italian: "Madonna degli Alberetti") is an oil on panel painting by Italian Renaissance artist Giovanni Bellini, executed in
1487. It is housed in the Gallerie dell'Accademia in Venice.
</item 8>

<item 9>
Malchiostro Annunciation
Malchiostro Annunciation is a painting by the Italian Renaissance artist Titian, completed around 1520, and housed in the Cathedral of Treviso, northern Italy.
</item 9>

<item 10>
Violante (Titian)
Violante is an oil painting attributed to Titian, dated to around 1515 and now held at the Kunsthistorisches Museum in Vienna.
</item 10>
=== END ITEM id=141a8ebe404b988a ===

=== ITEM id=221b7896dc93c8d6 ===
Gold sentences and facts:
Sentence 0: Donald Paul Werner (born March 8, 1953 in Appleton, Wisconsin) is a retired Major League Baseball catcher. He played during seven seasons at the major league level, playing for the Cincinnati Reds and Texas Rangers (baseball). In 1978, the Reds starting catcher, Johnny Bench, sat out 20 plus games with an injury which gave Don a starting role. On June 16 of the same year he caught the only no-hitter of Hall of Famer Tom Seaver's career. He was drafted by the Reds in the 5th round of the amateur draft. Werner played his first professional season with their Rookie League Gulf Coast Reds in 1971, and his last with Texas' Triple-A club, the Oklahoma RedHawks in .
  Fact 0.0: Donald Paul Werner was born on March 8, 1953 in Appleton, Wisconsin.
  Fact 0.1: Donald Paul Werner is a retired Major League Baseball catcher.
  Fact 0.2: Donald Paul Werner played during seven seasons at the major league level.
  Fact 0.3: Donald Paul Werner played for the Cincinnati Reds.
  Fact 0.4: Donald Paul Werner played for the Texas Rangers.
  Fact 0.5: In 1978, Johnny Bench, the Reds' starting catcher, sat out more than 20 games with an injury.
  Fact 0.6: Johnny Bench's injury in 1978 gave Donald Paul Werner a starting role.
  Fact 0.7: On June 16, 1978, Donald Paul Werner caught the only no-hitter of Hall of Famer Tom Seaver's career.
  Fact 0.8: The Cincinnati Reds drafted Donald Paul Werner in the 5th round of the amateur draft.
  Fact 0.9: Donald Paul Werner played his first professional season in 1971 with the Rookie League Gulf Coast Reds.
  Fact 0.10: Donald Paul Werner played his last professional season with Texas's Triple-A club, the Oklahoma RedHawks.
Sentence 1: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin (school district also serves parts of Shawano, Outagamie and Oconto counties), that serves students in grades 9 through 12. Its mascot is the Red Raider.
  Fact 1.0: Pulaski High School is a public high school in Pulaski, Wisconsin.
  Fact 1.1: Pulaski High School is in Brown County, Wisconsin.
  Fact 1.2: The school district of Pulaski High School also serves parts of Shawano, Outagamie and Oconto counties.
  Fact 1.3: Pulaski High School serves students in grades 9 through 12.
  Fact 1.4: The mascot of Pulaski High School is the Red Raider.
Sentence 2: John C. Petersen (November 2, 1842 – July 10, 1887) was an American butcher and farmer from Appleton, Wisconsin who served as a member of the Wisconsin State Assembly from Outagamie County. He was elected in 1878 as a Greenbacker, and was re-elected the next year as a "Greenback Democrat" (even though he was opposed by a Democrat).
  Fact 2.0: John C. Petersen was born on November 2, 1842.
  Fact 2.1: John C. Petersen died on July 10, 1887.
  Fact 2.2: John C. Petersen was an American butcher and farmer from Appleton, Wisconsin.
  Fact 2.3: John C. Petersen served as a member of the Wisconsin State Assembly from Outagamie County.
  Fact 2.4: John C. Petersen was elected in 1878 as a Greenbacker.
  Fact 2.5: John C. Petersen was re-elected the next year as a 'Greenback Democrat'.
  Fact 2.6: John C. Petersen was opposed by a Democrat in that re-election.
Sentence 3: Born in Green Bay, Wisconsin, Quinn was a realtor and served on the Green Bay Common Council, the Brown County, Wisconsin Board of Supervisors, the local Board of Education, and the Wisconsin State Assembly from 1955 until 1973. He was a Republican.
  Fact 3.0: Quinn was born in Green Bay, Wisconsin.
  Fact 3.1: Quinn was a realtor.
  Fact 3.2: Quinn served on the Green Bay Common Council from 1955 until 1973.
  Fact 3.3: Quinn served on the Brown County, Wisconsin Board of Supervisors from 1955 until 1973.
  Fact 3.4: Quinn served on the local Board of Education from 1955 until 1973.
  Fact 3.5: Quinn served in the Wisconsin State Assembly from 1955 until 1973.
  Fact 3.6: Quinn was a Republican.

Retrieved items:
<item 1>
Calamus, Wisconsin
Calamus is a town in Dodge County, Wisconsin, United States. The population was 1,005 at the 2000 census. The unincorporated community of South Beaver Dam is
located in the town. The unincorporated community of Lost Lake is also located partially in the town.
</item 1>

<item 2>
Beaver Dam, Wisconsin
Beaver Dam is a city in Dodge County, Wisconsin, United States, along Beaver Dam Lake and the Beaver Dam River. The estimated population was 16,564 in 2016,
making it the largest city primarily located in Dodge County. It is the principal city of the Beaver Dam Micropolitan Statistical area. The city is adjacent to
the Town of Beaver Dam.
</item 2>

<item 3>
Central Wisconsin Airport
Central Wisconsin Airport , referred to as "C-Way", is a public airport located southeast of the central business district of Mosinee, in Marathon County,
Wisconsin, United States. It is owned by Marathon County and Portage County. It is included in the Federal Aviation Administration (FAA) National Plan of
Integrated Airport Systems for 2019–2023, in which it is categorized as a non-hub primary commercial service facility. It is the fifth busiest of eight
commercial airports in Wisconsin in terms of passengers served.
</item 3>

<item 4>
Hill, Wisconsin
Hill is a town in Price County, Wisconsin, United States. The population was 364 at the 2000 census. Timms Hill, the highest point in Wisconsin, is located in
the town of Hill.
</item 4>

<item 5>
Don Werner
Donald Paul Werner (born March 8, 1953 in Appleton, Wisconsin) is a retired Major League Baseball catcher. He played during seven seasons at the major league
level, playing for the Cincinnati Reds and Texas Rangers (baseball). In 1978, the Reds starting catcher, Johnny Bench, sat out 20 plus games with an injury
which gave Don a starting role. On June 16 of the same year he caught the only no-hitter of Hall of Famer Tom Seaver's career. He was drafted by the Reds in the
5th round of the amateur draft. Werner played his first professional season with their Rookie League Gulf Coast Reds in 1971, and his last with Texas' Triple-A
club, the Oklahoma RedHawks in .
</item 5>

<item 6>
WAPL
WAPL (105.7 FM) is a classic rock formatted radio station licensed to Appleton, Wisconsin, that serves the Green Bay and Appleton-Oshkosh areas. The station is
owned by Woodward Communications, and has studios on College Avenue in Appleton, with transmitting facilities located near the WGBA Tower west of unincorporated
Shirley in the Town of Glenmore in southeastern Brown County.
</item 6>

<item 7>
Ivo Werner
Ivo Werner (born 19 August 1960) is a former professional tennis player originally from Czechoslovakia who competed for both his native country as well as West
Germany. Werner, who is now a tennis coach, immigrated to West Germany in 1982 and got citizenship two years later.
</item 7>

<item 8>
Nepeuskun, Wisconsin
Nepeuskun, sometimes called Nepeuskin is a town in Winnebago County, Wisconsin, United States. The population was 710 at the 2010 census. The unincorporated
communities of Koro and Rush Lake are located in the town.
</item 8>

<item 9>
Area codes 715 and 534
North American telephone area codes 715 and 534 are state of Wisconsin area codes covering most of the northern part of the state.
</item 9>

<item 10>
Columbus (town), Wisconsin
Columbus is a town in Columbia County, Wisconsin, United States. The population was 711 at the 2000 census. The city of Columbus lies mostly with the town
boundaries.
</item 10>
=== END ITEM id=221b7896dc93c8d6 ===
