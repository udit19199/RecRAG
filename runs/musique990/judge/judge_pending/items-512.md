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

This file has 2 items.

=== ITEM id=ac8755c96e9e468b ===
Gold sentences and facts:
Sentence 0: In the northeast, Slavs from the Kievan region colonized the territory that later would become the Grand Duchy of Moscow by subjugating and merging with the Finnic tribes already occupying the area. The city of Rostov, the oldest centre of the northeast, was supplanted first by Suzdal and then by the city of Vladimir, which become the capital of Vladimir-Suzdal'. The combined principality of Vladimir-Suzdal asserted itself as a major power in Kievan Rus' in the late 12th century. In 1169 Prince Andrey Bogolyubskiy of Vladimir-Suzdal sacked the city of Kiev and took over the title of the (Великий Князь/Velikiy Knyaz/Grand Prince or Grand Duke) to Vladimir, this way claiming the primacy in Rus'. Prince Andrey then installed his younger brother, who ruled briefly in Kiev while Andrey continued to rule his realm from Suzdal. In 1299, in the wake of the Mongol invasion, the metropolitan moved from Kiev to the city of Vladimir and Vladimir-Suzdal.
  Fact 0.0: Slavs from the Kievan region colonized the territory that later became the Grand Duchy of Moscow.
  Fact 0.1: The Slavs colonized the territory by subjugating and merging with the Finnic tribes already occupying the area.
  Fact 0.2: The city of Rostov, the oldest centre of the northeast, was supplanted first by Suzdal.
  Fact 0.3: The city of Rostov was then supplanted by the city of Vladimir.
  Fact 0.4: Vladimir became the capital of Vladimir-Suzdal'.
  Fact 0.5: The combined principality of Vladimir-Suzdal asserted itself as a major power in Kievan Rus' in the late 12th century.
  Fact 0.6: In 1169 Prince Andrey Bogolyubskiy of Vladimir-Suzdal sacked the city of Kiev.
  Fact 0.7: In 1169 Prince Andrey Bogolyubskiy took over the title of Grand Prince of Vladimir, claiming the primacy in Rus'.
  Fact 0.8: Prince Andrey then installed his younger brother, who ruled briefly in Kiev.
  Fact 0.9: Prince Andrey continued to rule his realm from Suzdal.
  Fact 0.10: In 1299, in the wake of the Mongol invasion, the metropolitan moved from Kiev to the city of Vladimir.
  Fact 0.11: In 1299, in the wake of the Mongol invasion, the metropolitan moved from Kiev to Vladimir-Suzdal.
Sentence 1: Rostov () is a town in Yaroslavl Oblast, Russia, one of the oldest in the country and a tourist center of the Golden Ring. It is located on the shores of Lake Nero, northeast of Moscow. Population:
  Fact 1.0: Rostov is a town in Yaroslavl Oblast, Russia.
  Fact 1.1: Rostov is one of the oldest towns in Russia.
  Fact 1.2: Rostov is a tourist center of the Golden Ring.
  Fact 1.3: Rostov is located on the shores of Lake Nero.
  Fact 1.4: Rostov is located northeast of Moscow.

Retrieved items:
<item 1>
Friend, Nebraska
As of the census of 2000, there were 1,174 people, 475 households, and 326 families residing in the city. The population density was 1,473.4 people per square
mile (566.6/km²). There were 516 housing units at an average density of 647.6 per square mile (249.0/km²). The racial makeup of the city was 98.64% White, 0.26%
Native American, 0.34% from other races, and 0.77% from two or more races. Hispanic or Latino of any race were 0.85% of the population.
</item 1>

<item 2>
Rostov
Rostov () is a town in Yaroslavl Oblast, Russia, one of the oldest in the country and a tourist center of the Golden Ring. It is located on the shores of Lake
Nero, northeast of Moscow. Population:
</item 2>

<item 3>
Archangelgorod Governorate
Archangelgorod Governorate (, "Arkhangelogorodskaya guberniya"), or the Government of Archangelgorod, was an administrative division (a "guberniya") of the
Tsardom of Russia and then the Russian Empire, which existed from 1708 until 1780. Its seat was in Archangel (modern Arkhangelsk). The governorate was located
in the north of the Russian Empire and bordered Siberia Governorate in the east, Kazan Governorate in the southeast, Moscow and Ingermanland Governorates in the
southwest, Sweden (later independent Finland) in the west, and Norway in north-west. In the north, the governorate was limited by the White and Barents Seas.
</item 3>

<item 4>
Kazakhstan
It shares borders of 6,846 kilometres (4,254 mi) with Russia, 2,203 kilometres (1,369 mi) with Uzbekistan, 1,533 kilometres (953 mi) with China, 1,051
kilometres (653 mi) with Kyrgyzstan, and 379 kilometres (235 mi) with Turkmenistan. Major cities include Nur-Sultan, Almaty, Karagandy, Shymkent, Atyrau, and
Oskemen. It lies between latitudes 40° and 56° N, and longitudes 46° and 88° E. While located primarily in Asia, a small portion of Kazakhstan is also located
west of the Urals in Eastern Europe.Kazakhstan's terrain extends west to east from the Caspian Sea to the Altay Mountains and north to south from the plains of
Western Siberia to the oases and deserts of Central Asia. The Kazakh Steppe (plain), with an area of around 804,500 square kilometres (310,600 sq mi), occupies
one-third of the country and is the world's largest dry steppe region.
</item 4>

<item 5>
Białystok
Białystok, like other major cities in Poland, is a city county (). The Legislative power in the city is vested in the unicameral Białystok City Council (),
which has 28 members. Council members are elected directly every four years, one of whom is the mayor, or President of Białystok (). Like most legislative
bodies, the City Council divides itself into committees which have the oversight of various functions of the city government. Bills passed by a simple majority
are sent to the mayor, who may sign them into law. If the mayor vetoes a bill, the Council has 30 days to override the veto by a two-thirds majority vote. The
current President of Białystok, elected for his first term in 2006, is Tadeusz Truskolaski won the elections as the Civic Platform's candidate, however, he has
no official connection with the party. In the first round of the elections he received 49% of the votes (42,889 votes altogether). In the later runoff he
defeated his rival candidate Marek Kozlowski from Law and Justice (), receiving 67% of the votes cast (53,018 votes).
</item 5>

<item 6>
Ulyanovsk Oblast
Ulyanovsk Oblast (Russian: Улья́новская о́бласть, Ulyanovskaya oblast) is a federal subject of Russia (an oblast). It is located in the Volga Federal District.
Its administrative center is the city of Ulyanovsk. Population: 1,292,799 (2010 Census).
</item 6>

<item 7>
History of Beijing
The city of Beijing has a long and rich history that dates back over 3,000 years. Prior to the unification of China by the First Emperor in 221 BC, Beijing had
been for centuries the capital of the ancient states of Ji and Yan. During the first millennia of imperial rule, Beijing was a provincial city in northern
China. Its stature grew in the 10th to the 13th centuries when the nomadic Khitan and forest - dwelling Jurchen peoples from beyond the Great Wall expanded
southward and made the city a capital of their dynasties, the Liao and Jin. When Kublai Khan made Dadu the capital of the Mongol - led Yuan dynasty (1279 --
1368), all of China was ruled from Beijing for the first time.
</item 7>

<item 8>
Rošpoh, Maribor
Rošpoh (; in older sources also "Rožpoh", ) is a dispersed settlement north of Maribor in northeastern Slovenia. The largest part of the settlement belongs to
the City Municipality of Maribor. The remaining part of the settlement belongs to the Municipality of Kungota.
</item 8>

<item 9>
Pietraszki, Warmian-Masurian Voivodeship
Pietraszki () is a village in the administrative district of Gmina Gołdap within Gołdap County Warmian-Masurian Voivodeship, in northern Poland. Pietraszki lies
close to the border with the Kaliningrad Oblast of Russia. and is approximately west of Gołdap and northeast of the regional capital Olsztyn.
</item 9>

<item 10>
Pidhirtsi Castle
Pidhirtsi Castle (; ) is a residential castle-fortress located in the village of Pidhirtsi in Lviv Oblast (province) western Ukraine, located eighty kilometers
east of Lviv. It was constructed by Guillaume Le Vasseur de Beauplan between 1635–1640 by order of the Polish-Lithuanian Commonwealth's Grand Crown Hetman
Stanisław Koniecpolski, on the place of the older fortress. The castle was then part of the Kingdom of Poland and it is regarded as the most valuable of
palace-garden complexes in the eastern borderlands (Kresy Wschodnie) of the former Polish-Lithuanian Commonwealth.
</item 10>

<item 11>
Gmina Osina
Gmina Osina is a rural gmina (administrative district) in Goleniów County, West Pomeranian Voivodeship, in north-western Poland. Its seat is the village of
Osina, which lies approximately north-east of Goleniów and north-east of the regional capital Szczecin.
</item 11>

<item 12>
Rodnowo
Rodnowo () is a village in the administrative district of Gmina Bartoszyce, within Bartoszyce County, Warmian-Masurian Voivodeship, in northern Poland, close to
the border with the Kaliningrad Oblast of Russia. It lies approximately west of Bartoszyce and north of the regional capital Olsztyn.
</item 12>

<item 13>
Kievan Rus'
In the northeast, Slavs from the Kievan region colonized the territory that later would become the Grand Duchy of Moscow by subjugating and merging with the
Finnic tribes already occupying the area. The city of Rostov, the oldest centre of the northeast, was supplanted first by Suzdal and then by the city of
Vladimir, which become the capital of Vladimir-Suzdal'. The combined principality of Vladimir-Suzdal asserted itself as a major power in Kievan Rus' in the late
12th century. In 1169 Prince Andrey Bogolyubskiy of Vladimir-Suzdal sacked the city of Kiev and took over the title of the (Великий Князь/Velikiy Knyaz/Grand
Prince or Grand Duke) to Vladimir, this way claiming the primacy in Rus'. Prince Andrey then installed his younger brother, who ruled briefly in Kiev while
Andrey continued to rule his realm from Suzdal. In 1299, in the wake of the Mongol invasion, the metropolitan moved from Kiev to the city of Vladimir and
Vladimir-Suzdal.
</item 13>

<item 14>
Xorazm Region
Xorazm Region (Uzbek: Xorazm viloyati, Хоразм вилояти, خارەزم ۋىلايەتى) or Khorezm Region as it is still more commonly known, is a viloyat (region) of
Uzbekistan located in the northwest of the country in the lower reaches of the Amu-Darya River. It borders with Turkmenistan, Karakalpakstan, and Bukhara
Region. It covers an area of 6,464 square kilometres (2,496 sq mi). The population is estimated to be around 1,776,700, with some 80% living in rural areas.
</item 14>

<item 15>
Smogorówka Dolistowska
Smogorówka Dolistowska is a village in the administrative district of Gmina Goniądz, within Mońki County, Podlaskie Voivodeship, in north-eastern Poland. It
lies approximately east of Goniądz, north-east of Mońki, and north-west of the regional capital Białystok.
</item 15>

<item 16>
Kempele
Kempele is a municipality just south of the city of Oulu in Northern Finland. Historically it was in the province of Oulu, but today it is in the region of
Northern Ostrobothnia. The population of Kempele is () and the municipality covers an area of (excluding sea), of which is inland waters (). The population
density is (). The municipality of Kempele was founded in 1867.
</item 16>

<item 17>
Lyuberetsky District
Lyuberetsky District () is an administrative and municipal district (raion), one of the thirty-six in Moscow Oblast, Russia. It is located in the central part
of the oblast east of the federal city of Moscow. The area of the district is . Its administrative center is the city of Lyubertsy. Population: 265,113 (2010
Census); The population of Lyubertsy accounts for 65.1% of the district's total population.
</item 17>

<item 18>
Vyshnivets Palace
The Vyshnivets Palace () or the Wiśniowiecki Palace () is located in the urban-type settlement of Vyshnivets (near the city of Zbarazh) in Ternopil Oblast of
western Ukraine. Historically, it was the main seat of the Wiśniowiecki princely family which takes its name from this castle.
</item 18>

<item 19>
Borcuchy
Borcuchy is a village in the administrative district of Gmina Bałtów, within Ostrowiec County, Świętokrzyskie Voivodeship, in south-central Poland. It lies
approximately north-west of Bałtów, north-east of Ostrowiec Świętokrzyski, and east of the regional capital Kielce.
</item 19>

<item 20>
Newcastle upon Tyne
Newcastle upon Tyne (locally / nj uː ˈkæsəl / (listen)), commonly known as Newcastle, is a city in Tyne and Wear, North East England, 103 miles (166 km) south
of Edinburgh and 277 miles (446 km) north of London on the northern bank of the River Tyne, 8.5 mi (13.7 km) from the North Sea. Newcastle is the most populous
city in the North East, and forms the core of the Tyneside conurbation, the eighth most populous urban area in the United Kingdom. Newcastle is a member of the
English Core Cities Group and is a member of the Eurocities network of European cities.
</item 20>

<item 21>
Wittenberg (district)
Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of
Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
</item 21>

<item 22>
Krasnyi Mak
Krasny Mak (; ; ) is a selo in Bakhchysarai Raion of the Autonomous Republic of Crimea, a territory recognized by a majority of countries as part of Ukraine and
incorporated by Russia as the Republic of Crimea. It is located in the Crimean Mountains, southerly of Bakhchysarai. The village stretches along the Bystryanka
creek, a tributary of the river Belbek. Population:
</item 22>

<item 23>
Chukotkan languages
Chukotkan (Chukotian, Chukotic) is a dialect cluster that forms one branch of the Chukotko-Kamchatkan language family. It is spoken in two autonomous regions at
the extreme northeast of Russia, bounded on the east by the Pacific and on the north by the Arctic.
</item 23>

<item 24>
Chelyabinsk
Chelyabinsk () is a city and the administrative center of Chelyabinsk Oblast, Russia, located in the northeast of the oblast, south of Yekaterinburg, just to
the east of the Ural Mountains, on the Miass River, on the border of Europe and Asia. Population:
</item 24>

<item 25>
Novgorod Governorate
Novgorod Governorate (, "Novgorodskaya guberniya", Government of Novgorod), was an administrative division (a "guberniya") of the Russian Empire and the Russian
SFSR, which existed from 1727 to 1776 and from 1796 to 1927. Its administrative center was in the city of Novgorod. The governorate was located in the northwest
of the European part of the Russian Empire.
</item 25>

<item 26>
North Korea
North Korea (Korean: ; MR: "Chosŏn" or literally ; MR: "Pukchosŏn"), officially the Democratic People's Republic of Korea (DPRK or DPR Korea; Korean: , "Chosŏn
Minjujuŭi Inmin Konghwaguk"), is a country in East Asia constituting the northern part of the Korean Peninsula, with Pyongyang the capital and the largest city
in the country. To the north and northwest, the country is bordered by China and by Russia along the Amnok (known as the Yalu in Chinese) and Tumen rivers and
to the south it is bordered by South Korea, with the heavily fortified Korean Demilitarized Zone (DMZ) separating the two. Nevertheless, North Korea, like its
southern counterpart, claims to be the legitimate government of the entire peninsula and adjacent islands.
</item 26>

<item 27>
Nieuwsblad van het Noorden
The Nieuwsblad van het Noorden (; "Newspaper of the North") is a former regional daily newspaper from the city of Groningen in the Netherlands. It was published
from 1888 to 2002, when it was merged with the "Groninger Dagblad" and the "Drentse Courant" into the "Dagblad van het Noorden", which published its first
edition on 2 April 2002.
</item 27>

<item 28>
Vladimir-Suzdal
Vladimir-Suzdal (, "Vladimirsko-Suzdal'skaya"), also Vladimir-Suzdalian Rus' formally known as the Grand Duchy of Vladimir (1157–1331) (,
"Vladimiro-Suzdal'skoye knyazhestvo"; ), was one of the major principalities that succeeded Kievan Rus' in the late 12th century, centered in
Vladimir-on-Klyazma. With time the principality grew into a grand duchy divided into several smaller principalities. After being conquered by the Mongol Empire,
the principality became a self-governed state headed by its own nobility. A governorship of principality, however, was prescribed by a Khan declaration (jarlig)
issued from the Golden Horde to a noble family of any of smaller principalities.
</item 28>

<item 29>
Estonia
The capital of Danish Estonia (Danish: Hertugdømmet Estland) was Reval (Tallinn), founded at the place of Lyndanisse after the invasion of 1219. The Danes built
the fortress of Castrum Danorum at Toompea Hill. Estonians still call their capital "Tallinn", which according to legend derives from Taani linna (meaning
Danish town or castle). Reval was granted Lübeck city rights (1248) and joined the Hanseatic League. Even today, Danish influence can be seen in heraldic
symbols. The Danish cross is on the city of Tallinn's coat of arms, and Estonia's coat of arms displays three lions similar to those found on the Danish coat of
arms.
</item 29>

<item 30>
Opuwo
Opuwo is the capital of the Kunene Region in north-western Namibia. The town is situated about 720 km north-northwest from the capital Windhoek, and has a
population of 7,500.
</item 30>

<item 31>
Bergen, North Dakota
Bergen is a city in McHenry County, North Dakota, United States. The population was just 7 at the 2010 Census. It is part of the Minot Micropolitan Statistical
Area. Bergen was founded in 1905 and named after Bergen, Norway.
</item 31>

<item 32>
Krasnovishersky District
Krasnovishersky District () is an administrative district (raion) of Perm Krai, Russia; one of the thirty-three in the krai. Municipally, it is incorporated as
Krasnovishersky Municipal District. It is located in the northeast of the krai, in the valley of the Vishera River, and borders with the Komi Republic in the
north, Sverdlovsk Oblast in the east, Cherdynsky District in the west, Solikamsky District in the south, and with the territory of the town of krai significance
of Alexandrovsk in the southeast. The area of the district is . Its administrative center is the town of Krasnovishersk. Population: The population of
Krasnovishersk accounts for 71.4% of the district's total population.
</item 32>

<item 33>
Sokolniki District
Sokolniki District () is a district of the Eastern Administrative Okrug of the federal city of Moscow located in the north-east corner of the city. Population:
</item 33>

<item 34>
Old Fort Providence
Old Fort Providence, located near the mouth of Yellowknife Bay, Northwest Territories, Canada, was one of the first fur trading outposts on Great Slave Lake.
Peter Pond of the North West Company first proposed trading with the Dene around Great Slave Lake in 1786. In 1789, Alexander Mackenzie initiated a period of
trade with the Yellowknives and Tłı̨chǫ (formerly known as Dogrib) Dene and instructed his assistant, Laurent Leroux, to start a trading post in this area. The
post was not a major centre for fur trading and was used primarily as a supply centre for other, more important trading posts or expeditions. It served, for
example, as a base of supply for Sir John Franklin's Coppermine expedition towards the Arctic Ocean in 1820. It was located within a productive fishery used for
generations by the Dene around Yellowknife Bay and helped supply meat and fish for traders at Great Slave Lake. The Hudson's Bay Company took over the post in
1821 after the demise of the North West Company, but the settlement was in decline and it closed in 1823.
</item 34>

<item 35>
Boston
Boston has been a noted religious center from its earliest days. The Roman Catholic Archdiocese of Boston serves nearly 300 parishes and is based in the
Cathedral of the Holy Cross (1875) in the South End, while the Episcopal Diocese of Massachusetts, with the Cathedral Church of St. Paul (1819) as its episcopal
seat, serves just under 200 congregations. Unitarian Universalism has its headquarters on Beacon Hill. The Christian Scientists are headquartered in Back Bay at
the Mother Church (1894). The oldest church in Boston is First Church in Boston, founded in 1630. King's Chapel, the city's first Anglican church, was founded
in 1686 and converted to Unitarianism in 1785. Other churches include Christ Church (better known as Old North Church, 1723), the oldest church building in the
city, Trinity Church (1733), Park Street Church (1809), Old South Church (1874), Jubilee Christian Church and Basilica and Shrine of Our Lady of Perpetual Help
on Mission Hill (1878).
</item 35>

<item 36>
Pitkyaranta
Pitkyaranta (; ; ) is a town and the administrative center of Pitkyarantsky District of the Republic of Karelia, Russia, located on the northeastern coast of
Lake Ladoga. Population:
</item 36>

<item 37>
Wichita Northeast Magnet High School
Wichita Northeast Magnet High School, known locally as Northeast, is a magnet high school for the Wichita School District and is located in Bel Aire, Kansas,
United States. Wichita Northeast Magnet High School was the first magnet high school in Kansas. The magnet areas at Northeast include visual arts, science, and
law. Students are also exposed to mathematics and language arts. Since it is a magnet school, there is no district boundary placed by the school district,
meaning any high school age student within the Wichita city limits, can attend the school without requiring a special transfer, they still, however, are
required to apply for the school, then students are selected at random to attend.
</item 37>

<item 38>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 38>

<item 39>
Suraż
Suraż, which has a long and rich history, and was a royal town in the Kingdom of Poland, currently is one of the smallest municipalities of the country, with a
population of only 1012 (as of June 30, 2012).
</item 39>

<item 40>
Biłgoraj County
Biłgoraj County () is a unit of territorial administration and local government (powiat) in Lublin Voivodeship, eastern Poland. It was established on January 1,
1999, as a result of the Polish local government reforms passed in 1998. Its administrative seat and largest town is Biłgoraj, which lies south of the regional
capital Lublin. The county contains three other towns: Tarnogród, lying south of Biłgoraj, Józefów, lying east of Biłgoraj, and Frampol, north of Biłgoraj.
</item 40>

<item 41>
Near East
One such institution is the Centre for the Study of Ancient Documents (CSAD) founded by and located centrally at Oxford University, Great Britain. Among its
many activities CSAD numbers "a long-term project to create a library of digitised images of Greek inscriptions." These it arranges by region. The Egypt and the
Near East region besides Egypt includes Cyprus, Persia and Afghanistan but not Asia Minor (a separate region).
</item 41>

<item 42>
Obice
Obice is a village in the administrative district of Gmina Morawica, within Kielce County, Świętokrzyskie Voivodeship, in south-central Poland. It lies
approximately south of Morawica and south of the regional capital Kielce.
</item 42>

<item 43>
Brandýs nad Labem-Stará Boleslav
Brandýs nad Labem-Stará Boleslav (; ) is an administratively united pair of towns in the Central Bohemian Region of the Czech Republic, in the heart of the
agricultural region of Polabí, about 25 km northeast from Prague. It is part of the Prague metropolitan area. It lies upon the Elbe river, Brandýs nad Labem on
the left bank and Stará Boleslav on the right bank.
</item 43>

<item 44>
Leninsk-Kuznetsky District
Leninsk-Kuznetsky District (, ) is an administrative district (raion), one of the nineteen in Kemerovo Oblast, Russia. As a municipal division, it is
incorporated as Leninsk-Kuznetsky Municipal District. It is located in the west of the oblast. The area of the district is . Its administrative center is the
city of Leninsk-Kuznetsky (which is not administratively a part of the district). Population: 27,825 (2002 Census);
</item 44>

<item 45>
Zhejiang
The Song dynasty reëstablished unity around 960. Under the Song, the prosperity of South China began to overtake that of North China. After the north was lost
to the Jurchen Jin dynasty in 1127 following the Jingkang Incident, Hangzhou became the capital of the Southern Song under the name Lin'an. Renowned for its
prosperity and beauty, it may have been the largest city in the world at the time. From then on, north Zhejiang and neighboring south Jiangsu have been
synonymous with luxury and opulence in Chinese culture. The Mongol conquest and the establishment of the Yuan dynasty in 1279 ended Hangzhou's political clout,
but its economy continued to prosper. Marco Polo visited the city, which he called "Kinsay" (after the Chinese Jingshi, meaning "Capital City") claiming it was
"the finest and noblest city in the world".
</item 45>

<item 46>
Orthodox Judaism
Although sizable Orthodox Jewish communities are located throughout the United States, many American Orthodox Jews live in New York State, particularly in the
New York City Metropolitan Area. Two of the main Orthodox communities in the United States are located in New York City and Rockland County. In New York City,
the neighborhoods of Borough Park, Midwood, Williamsburg, and Crown Heights, located in the borough of Brooklyn, have particularly large Orthodox communities.
The most rapidly growing community of American Orthodox Jews is located in Rockland County and the Hudson Valley of New York, including the communities of
Monsey, Monroe, New Square, and Kiryas Joel. There are also sizable and rapidly growing Orthodox communities throughout New Jersey, particularly in Lakewood,
Teaneck, Englewood, Passaic, and Fair Lawn.
</item 46>

<item 47>
New Albin, Iowa
New Albin is a city in Iowa Township, Allamakee County, Iowa, United States. It is the farthest northeast town in Iowa, located on the Mississippi River and the
Minnesota border. The population was 522 at the 2010 census.
</item 47>

<item 48>
Ulitsa Akademika Korolyova
Ulitsa Akademika Korolyova (, ) is a station of the Moscow Monorail. It is located in the Ostankino District of the North-Eastern Administrative Okrug of
Moscow.
</item 48>

<item 49>
Bucharest
Bucharest has a humid continental climate (Dfa), with warm to hot, humid summers and cold, snowy winters. Owing to its position on the Romanian Plain, the
city's winters can get windy, though some of the winds are mitigated due to urbanisation. Winter temperatures often dip below 0 °C (32 °F), sometimes even to
−20 °C (−4 °F). In summer, the average temperature is 23 °C (73 °F) (the average for July and August). Temperatures frequently reach 35 to 40 °C (95 to 104 °F)
in midsummer in the city centre. Although average precipitation and humidity during summer are low, occasional heavy storms occur. During spring and autumn,
daytime temperatures vary between 17 and 22 °C (63 and 72 °F), and precipitation during spring tends to be higher than in summer, with more frequent yet milder
periods of rain.
</item 49>

<item 50>
Alūksne
Alūksne () is a town on the shores of Lake Alūksne in northeastern Latvia near the borders with Estonia and Russia. It is the seat of Alūksne municipality.
Alūksne is the highest elevated Latvian city, located in East Vidzeme Upland at 217 m above sea level. The high elevation of the city affects the social and
physical arrangement of the place.
</item 50>

<item 51>
Erazmów
Erazmów is a village in the administrative district of Gmina Koluszki, within Łódź East County, Łódź Voivodeship, in central Poland. It lies approximately
north-east of Koluszki and east of the regional capital Łódź.
</item 51>

<item 52>
East Prussia
Because the duchy was outside of the core Holy Roman Empire, the prince-electors of Brandenburg were able to proclaim themselves King of Prussia beginning in
1701. After the annexation of most of western Royal Prussia in the First Partition of the Polish-Lithuanian Commonwealth in 1772, eastern (ducal) Prussia was
connected by land with the rest of the Prussian state and was reorganized as a province the following year (1773). Between 1829 and 1878, the Province of East
Prussia was joined with West Prussia to form the Province of Prussia.
</item 52>

<item 53>
Molotov–Ribbentrop Pact
Of the territories of Poland annexed by the Soviet Union between 1939 and 1940, the region around Białystok and a minor part of Galicia east of the San river
around Przemyśl were returned to the Polish state at the end of World War II. Of all other territories annexed by the USSR in 1939–40, the ones detached from
Finland (Karelia, Petsamo), Estonia (Ingrian area and Petseri County) and Latvia (Abrene) remained part of the Russian Federation, the successor state of the
Soviet Union, after 1991. Northern Bukovina, Southern Bessarabia and Hertza remain part of Ukraine.
</item 53>

<item 54>
Krasnolipie
Krasnolipie () is a village in the administrative district of Gmina Braniewo, within Braniewo County, Warmian-Masurian Voivodeship, in northern Poland, close to
the border with the Kaliningrad Oblast of Russia. It lies approximately east of Braniewo and north-west of the regional capital Olsztyn.
</item 54>

<item 55>
Oboyansky District
Oboyansky District () is an administrative and municipal district (raion), one of the twenty-eight in Kursk Oblast, Russia. It is located in the south of the
oblast. The area of the district is . Its administrative center is the town of Oboyan. Population: 35,815 (2002 Census); The population of Oboyan accounts for
43.7% of the district's total population.
</item 55>

<item 56>
City Municipality of Velenje
The City Municipality of Velenje (; ) is one of eleven city municipalities of Slovenia. It lies in eastern Slovenia and was established in 1994. Its centre is
the town of Velenje. The area traditionally belongs to the region of Styria and has been since 1995 included in Savinja Statistical Region.
</item 56>

<item 57>
Namangan
Namangan (also in ) is a city in eastern Uzbekistan. It is the administrative, economic, and cultural center of Namangan Region. Namangan is located in the
northern edge of the Fergana Valley, less than 30 km from the Kyrgyzstan border. The city is served by Namangan Airport.
</item 57>

<item 58>
Semikarakorsky District
Semikarakorsky District () is an administrative and municipal district (raion), one of the forty-three in Rostov Oblast, Russia. It is located in the center of
the oblast. The area of the district is . Its administrative center is the town of Semikarakorsk. Population: 52,833 (2010 Census); The population of
Semikarakorsk accounts for 45.2% of the district's total population.
</item 58>

<item 59>
Neftçala
Neftçala (also known as Neftchala) is a city and the capital of the Neftchala Rayon of Azerbaijan. In the city, there is palace of culture, regional study
museum and gallery museum.
</item 59>

<item 60>
Slavs
Pomors are distinguished by the presence of Y Haplogroup N among them. Postulated to originate from southeast Asia, it is found at high rates in Uralic peoples.
Its presence in Pomors (called "Northern Russians" in the report) attests to the non-Slavic tribes (mixing with Finnic tribes of northern Eurasia). Autosomally,
Russians are generally similar to populations in central-eastern Europe but some northern Russians are intermediate to Finno-Ugric groups.
</item 60>

<item 61>
Sochi railway station
Sochi railway station () () is the largest of the four railway stations in Sochi, and one of the largest railway stations in Krasnodar Krai. It is part of North
Caucasus Railway and located in the Tsentralny City District of Sochi.
</item 61>

<item 62>
Ukraine
Following the Invasion of Poland in September 1939, German and Soviet troops divided the territory of Poland. Thus, Eastern Galicia and Volhynia with their
Ukrainian population became part of Ukraine. For the first time in history, the nation was united.In 1940, the Soviets annexed Bessarabia and northern Bukovina.
The Ukrainian SSR incorporated the northern and southern districts of Bessarabia, northern Bukovina, and the Hertsa region. But it ceded the western part of the
Moldavian Autonomous Soviet Socialist Republic to the newly created Moldavian Soviet Socialist Republic. These territorial gains of the USSR were
internationally recognized by the Paris peace treaties of 1947.
</item 62>

<item 63>
Jabukovac, Negotin
Jabukovac (, , derived from "Jabuka" - apple) is a village in Serbia. It is located in the municipality of Negotin, in the Bor District, near the borders
between Serbia, Romania and Bulgaria.
</item 63>

<item 64>
Minsk Region
Minsk Region or Minsk Voblasć or Minsk Oblast (, "Minskaja vobłasć" ; , "Minskaja oblastj") is one of the regions of Belarus. Its administrative center is
Minsk, although it is a separate administrative territorial entity of Belarus. As of 2011, the region's population is 1,411,500.
</item 64>

<item 65>
Tashtagolsky District
Tashtagolsky District () is an administrative district (raion), one of the nineteen in Kemerovo Oblast, Russia. As a municipal division, it is incorporated as
Tashtagolsky Municipal District. It is located in the south of the oblast. The area of the district is . Its administrative center is the town of Tashtagol
(which is not administratively a part of the district). Population: 34,545 (2002 Census);
</item 65>

<item 66>
Labanoras Regional Park
Labanoras Regional Park, established in 1992, is located 80 kilometers northeast of Lithuania's capital, Vilnius. Covering 553 hectares, it is the largest
regional park in the country.
</item 66>

<item 67>
Irkutsky District
Irkutsky District () is an administrative district, one of the thirty-three in Irkutsk Oblast, Russia. Municipally, it is incorporated as Irkutsky Municipal
District. It is located in the south of the oblast. The area of the district is . Its administrative center is the city of Irkutsk (which is not
administratively a part of the district). As of the 2010 Census, the total population of the district was 84,322.
</item 67>

<item 68>
Yaroslavl
Yaroslavl () is a city and the administrative center of Yaroslavl Oblast, Russia, located northeast of Moscow. The historic part of the city, a World Heritage
Site, is located at the confluence of the Volga and the Kotorosl Rivers. It is one of the Golden Ring cities, a group of historic cities northeast of Moscow
that have played an important role in Russian history. In 2010, the city had a population of 591,486.
</item 68>

<item 69>
Dobjoi
Dobjoi is a village in the Tibet Autonomous Region of China north east of Shigatse. It lies at an altitude of 4,410 metres (14,471 feet).
</item 69>

<item 70>
Russian Far East
The Russian Far East (Russian: Дальний Восток России, tr. Dal'niy Vostok Rossii; IPA: (ˈdaljnjɪj vɐˈstok rɐˈsjiɪ)) is the Russian part of the Far East, i.e. the
extreme east parts of Russia, between Lake Baikal in Eastern Siberia and the Pacific Ocean. The Far Eastern Federal District, which covers this area, borders
with the Siberian Federal District to the west. The Far Eastern Federal District has land borders with the People's Republic of China and North Korea to the
south west and maritime borders with Japan and the United States. Although traditionally considered part of Siberia, the Russian Far East is categorized
separately from Siberia in Russian regional schemes (and previously during the Soviet era when it was called the Soviet Far East).
</item 70>

<item 71>
Senica District
Senica District ("okres Senica") is a district in the Trnava Region of western Slovakia. The district is relatively rich in natural resources oil, gas, lignite.
It is industrial district, in the late period had been established here new industrial facilities. Senica District in its present borders had been established
in 1996. Administrative, cultural and economic center is its seat and largest town Senica. In Senica District is located spa Smrdáky and of cultural importance
is also basilica in Šaštín.
</item 71>

<item 72>
Moscow Kremlin
The Moscow Kremlin (Russian: Моско́вский Кремль, tr. Moskovskiy Kreml, IPA: (mɐˈskofskjɪj krjemlj)), usually referred to as the Kremlin, is a fortified complex
at the heart of Moscow, overlooking the Moskva River to the south, Saint Basil's Cathedral and Red Square to the east, and the Alexander Garden to the west. It
is the best known of the kremlins (Russian citadels) and includes five palaces, four cathedrals, and the enclosing Kremlin Wall with Kremlin towers. Also within
this complex is the Grand Kremlin Palace that was formerly the tsar's Moscow residence. The complex serves as the official residence of the President of the
Russian Federation.
</item 72>

<item 73>
Bukovina
A region of Moldavia during the Middle Ages, the territory of what became known as Bukovina was, from 1774 to 1918, an administrative division of the Habsburg
Monarchy, the Austrian Empire, and Austria-Hungary. After World War I, Romania established its control over Bukovina. In 1940, the northern half of Bukovina was
annexed by the Soviet Union in violation of the Molotov–Ribbentrop Pact, and currently is part of Ukraine.
</item 73>

<item 74>
Schmidt Island
Schmidt Island () is one of the islands of the Severnaya Zemlya group in the Russian Arctic and was named after Soviet scientist and first head of the Chief
Directorate of the Northern Sea Route, Otto Schmidt. It is located at the far northwestern end of the archipelago and lies slightly south of the Arctic Cape on
Komsomolets Island.
</item 74>

<item 75>
Beryslav Raion
Beryslav Raion (, ) is one of the 18 administrative raions (a "district") of Kherson Oblast in southern Ukraine. Its administrative center is located in the
city of Beryslav. Its population was 55,976 as of the 2001 Ukrainian Census. Current population:
</item 75>

<item 76>
Donja Borina
Donja Borina () is a village in Serbia. It is situated in the Mali Zvornik municipality, in the Mačva District of Central Serbia. The village has a Serb ethnic
majority and its population was 1,731 in 2002.
</item 76>

<item 77>
Dmitry Borisovich
Dmitry Borisovich (; 11 September 1253, Rostov – 1294, Rostov) was a Russian nobleman. He was the eldest of the three sons of Prince Rostov Boris Vasylkovych
from his marriage to Princess Maria Yaroslavna of Murom. He was Prince of Rostov (1278–1286 and 1288–1294) and Prince of Uglich (1285–1288).
</item 77>

<item 78>
Russian language
Russian (ру́сский язы́к, russkiy yazyk, pronounced [ˈruskʲɪj jɪˈzɨk] ( listen)) is an East Slavic language and an official language in Russia, Belarus,
Kazakhstan, Kyrgyzstan and many minor or unrecognised territories. It is an unofficial but widely-spoken language in Ukraine, Latvia, Estonia, and to a lesser
extent, the other countries that were once constituent republics of the Soviet Union and former participants of the Eastern Bloc. Russian belongs to the family
of Indo-European languages and is one of the three living members of the East Slavic languages. Written examples of Old East Slavonic are attested from the 10th
century onwards.
</item 78>

<item 79>
Apulia
It is bordered by the other Italian regions of Molise to the north, Campania to the west, and Basilicata to the southwest. Across the Adriatic and Ionian Seas,
it faces Albania, Bosnia-Herzegovina, Croatia, Greece, and Montenegro. Its capital city is Bari.
</item 79>

<item 80>
North East Side (Denver)
The North East Side (Denver), is a region/area located in both Denver County and Adams County. The neighborhoods located within Denver's north east side are
Elyria-Swansea, Commerce City, and Derby. As of the 2007 Denver Piton Foundation and the United States Census Bureau, the region/area had a total population of
53,541 people.
</item 80>

<item 81>
Thuringia
During the Middle Ages, Thuringia was situated at the border between Germanic and Slavic territories, marked by the Saale river. The Ostsiedlung movement led to
the assimilation of Slavic people between the 11th and the 13th century under German rule. The population growth increased during the 18th century and stayed
high until World War I, before it slowed within the 20th century and changed to a decline since 1990. Since the beginning of Urbanisation around 1840, the
Thuringian cities have higher growth rates resp. smaller rates of decline than rural areas (many villages lost half of their population since 1950, whereas the
biggest cities (Erfurt and Jena) keep growing).
</item 81>

<item 82>
Ulchsky District
Ulchsky District () is an administrative and municipal district (raion), one of the seventeen in Khabarovsk Krai, Russia. It is located in the east of the krai.
The area of the district is . Its administrative center is the rural locality (a "selo") of Bogorodskoye. Population: The population of Bogorodskoye accounts
for 20.8% of the district's total population.
</item 82>

<item 83>
Tolyatti
The construction of the Kuybyshev Dam and Hydroelectric Station on the Volga River in the 1950s created the Kuybyshev Reservoir, which covered the existing
location of the city, and it was completely rebuilt on a new site. In 1964, the city was renamed Tolyatti (after Palmiro Togliatti, the longest-serving
secretary of the Italian Communist Party).
</item 83>

<item 84>
Warsaw
The University of Warsaw was established in 1816, when the partitions of Poland separated Warsaw from the oldest and most influential Polish academic center, in
Kraków. Warsaw University of Technology is the second academic school of technology in the country, and one of the largest in East-Central Europe, employing
2,000 professors. Other institutions for higher education include the Medical University of Warsaw, the largest medical school in Poland and one of the most
prestigious, the National Defence University, highest military academic institution in Poland, the Fryderyk Chopin University of Music the oldest and largest
music school in Poland, and one of the largest in Europe, the Warsaw School of Economics, the oldest and most renowned economic university in the country, and
the Warsaw University of Life Sciences the largest agricultural university founded in 1818.
</item 84>

<item 85>
Wojkowo
Wojkowo () is a village in the administrative district of Gmina Bisztynek, within Bartoszyce County, Warmian-Masurian Voivodeship, in northern Poland. It lies
approximately north-east of Bisztynek, south-east of Bartoszyce, and north-east of the regional capital Olsztyn.
</item 85>

<item 86>
Swedish Livonia
Swedish Livonia () was a dominion of the Swedish Empire from 1629 until 1721. The territory, which constituted the southern part of modern Estonia (including
the island of Ösel ceded by Denmark after the Treaty of Brömsebro) and the northern part of modern Latvia (the Vidzeme region), represented the conquest of the
major part of the Polish-Lithuanian Duchy of Livonia during the 1600–1629 Polish-Swedish War. Parts of Livonia and the city of Riga were under Swedish control
as early as 1621 and the situation was formalized in Truce of Altmark 1629, but the whole territory was not ceded formally until the Treaty of Oliva in 1660.
The minority part of the Wenden Voivodeship retained by the Polish–Lithuanian Commonwealth was renamed the Inflanty Voivodeship (""Livonian Principality""),
which today corresponds to the Latgale region of Latvia.
</item 86>

<item 87>
Zhukovsky District, Kaluga Oblast
Zhukovsky District () is an administrative and municipal district (raion), one of the twenty-four in Kaluga Oblast, Russia. It is located in the northeast of
the oblast. The area of the district is . Its administrative center is the town of Zhukov. Population: 46,180 (2002 Census); The population of Zhukov accounts
for 24.8% of the district's total population.
</item 87>

<item 88>
Oblasts of the Soviet Union
The oblasts of the Soviet Union were second-level entities of the Soviet Union, and first-level entities of the republics of the Soviet Union.
</item 88>

<item 89>
Moscow
Moscow is situated on the Moskva River in the Central Federal District of European Russia, making it Europe's most populated inland city. The city is well known
for its architecture, particularly its historic buildings such as Saint Basil's Cathedral with its brightly coloured domes. With over 40 percent of its
territory covered by greenery, it is one of the greenest capitals and major cities in Europe and the world, having the largest forest in an urban area within
its borders -- more than any other major city -- even before its expansion in 2012. The city has served as the capital of a progression of states, from the
medieval Grand Duchy of Moscow and the subsequent Tsardom of Russia to the Russian Empire to the Soviet Union and the contemporary Russian Federation.
</item 89>

<item 90>
East Prussia
After the expulsion of the German population ethnic Russians, Belarusians, and Ukrainians were settled in the northern part. In the Soviet part of the region, a
policy of eliminating all remnants of German history was pursued. All German place names were replaced by new Russian names. The exclave was a military zone,
which was closed to foreigners; Soviet citizens could only enter with special permission. In 1967 the remnants of Königsberg Castle were demolished on the
orders of Leonid Brezhnev to make way for a new "House of the Soviets".
</item 90>

<item 91>
Brzyska Wola
Brzyska Wola (, "Brys’ka Volia") is a village in the administrative district of Gmina Kuryłówka, within Leżajsk County, Subcarpathian Voivodeship, in
south-eastern Poland. It lies approximately north-east of Kuryłówka, north-east of Leżajsk, and north-east of the regional capital Rzeszów.
</item 91>

<item 92>
Bondary
Bondary is a village in the administrative district of Gmina Michałowo, within Białystok County, Podlaskie Voivodeship, in north-eastern Poland, close to the
border with Belarus. It lies approximately south-east of Michałowo and south-east of the regional capital Białystok.
</item 92>

<item 93>
Russian Soviet Federative Socialist Republic
On April 17, 1946, the Kaliningrad Oblast — the northern portion of the former German province of East Prussia—was annexed by the Soviet Union and made part of
the Russian SFSR.
</item 93>

<item 94>
European Russia
European Russia is the western part of Russia that is a part of Eastern Europe. With a population of 110 million people, European Russia has about 77% of
Russia's population, but covers less than 25% of Russia's territory. European Russia includes Moscow and Saint Petersburg, the two largest cities in Russia.
</item 94>

<item 95>
Kaliningrad
Kaliningrad (Russian: Калининград, IPA: (kəljɪnjɪnˈɡrat); former German name: Königsberg; Yiddish: קעניגסבערג, Kenigsberg; Russian: Кёнигсберг, tr. Kyonigsberg;
Old Prussian: Twangste, Kunnegsgarbs, Knigsberg) is the administrative center of Kaliningrad Oblast, a Russian exclave between Poland and Lithuania on the
Baltic Sea.
</item 95>

<item 96>
Kievan Rus'
Prior to the emergence of Kievan Rus' in the 9th century AD, the lands between the Baltic Sea and Black Sea were primarily populated by eastern Slavic tribes.
In the northern region around Novgorod were the Ilmen Slavs and neighboring Krivichi, who occupied territories surrounding the headwaters of the West Dvina,
Dnieper, and Volga Rivers. To their north, in the Ladoga and Karelia regions, were the Finnic Chud tribe. In the south, in the area around Kiev, were the
Poliane, a group of Slavicized tribes with Iranian origins, the Drevliane to the west of the Dnieper, and the Severiane to the east. To their north and east
were the Vyatichi, and to their south was forested land settled by Slav farmers, giving way to steppelands populated by nomadic herdsmen.
</item 96>

<item 97>
Brinovščica
Brinovščica (; in older sources also "Brinošica", ) is a small settlement in the hills north of Sodražica in southern Slovenia. It lies in the Municipality of
Ribnica, part of the traditional region of Lower Carniola, and is now included in the Southeast Slovenia Statistical Region.
</item 97>

<item 98>
Museum of Ukrainian folk art
The National Folk Decorative Art Museum is one of the largest art museums in Ukraine. It is located on the grounds of the Kiev Pechersk Lavra and is housed in
the former Metropolitan's residence and the adjacent Annunciation
</item 98>

<item 99>
ISO 3166-2:BY
ISO 3166-2:BY is the entry for Belarus in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 99>

<item 100>
Lebedyansky District
Lebedyansky District () is an administrative and municipal district (raion), one of the eighteen in Lipetsk Oblast, Russia. It is located in the northern
central part of the oblast. The area of the district is . Its administrative center is the town of Lebedyan. Population: 46,644 (2002 Census); The population of
Lebedyan accounts for 48.7% of the district's total population.
</item 100>
=== END ITEM id=ac8755c96e9e468b ===

=== ITEM id=7cb88e9ff652d92b ===
Gold sentences and facts:
Sentence 0: A Distinguished Member of the Humane Society is an 1831 oil on canvas work by English painter Sir Edwin Henry Landseer depicting a Newfoundland dog. The original was damaged in a flood whilst on loan to the Tate Gallery in 1928, and was returned to public view for the first time in 50 years after it was restored in 2009.
  Fact 0.0: A Distinguished Member of the Humane Society is an 1831 oil on canvas work.
  Fact 0.1: A Distinguished Member of the Humane Society was painted by English painter Sir Edwin Henry Landseer.
  Fact 0.2: A Distinguished Member of the Humane Society depicts a Newfoundland dog.
  Fact 0.3: The original A Distinguished Member of the Humane Society was damaged in a flood whilst on loan to the Tate Gallery in 1928.
  Fact 0.4: The original was returned to public view for the first time in 50 years after it was restored in 2009.
Sentence 1: Sir Edwin Landseer Lutyens, (; ; 29 March 1869 – 1 January 1944) was an English architect known for imaginatively adapting traditional architectural styles to the requirements of his era. He designed many English country houses, war memorials and public buildings. In his biography, the writer Christopher Hussey wrote, "In his lifetime (Lutyens) was widely held to be our greatest architect since Wren if not, as many maintained, his superior". The architectural historian Gavin Stamp described him as "surely the greatest British architect of the twentieth (or of any other) century".
  Fact 1.0: Sir Edwin Landseer Lutyens was an English architect.
  Fact 1.1: Sir Edwin Landseer Lutyens was born on 29 March 1869 and died on 1 January 1944.
  Fact 1.2: Sir Edwin Landseer Lutyens was known for imaginatively adapting traditional architectural styles to the requirements of his era.
  Fact 1.3: Sir Edwin Landseer Lutyens designed many English country houses, war memorials and public buildings.
  Fact 1.4: The writer Christopher Hussey wrote that in his lifetime Lutyens was widely held to be our greatest architect since Wren if not, as many maintained, his superior.
  Fact 1.5: The architectural historian Gavin Stamp described Lutyens as 'surely the greatest British architect of the twentieth (or of any other) century'.

Retrieved items:
<item 1>
Wednesday Addams
In Addams' cartoons, which first appeared in The New Yorker, Wednesday and other members of the family had no names. When the characters were adapted to the
1964 television series, Charles Addams gave her the name ``Wednesday '', based on the well - known nursery rhyme line,`` Wednesday's child is full of woe''. She
is the sister of Pugsley Addams (and, in the movie Addams Family Values, also the sister of Pubert Addams), and she is the only daughter of Gomez and Morticia
Addams.
</item 1>

<item 2>
Hank Voight
In ``Start Digging '', Hank is offered a meritorious promotion to Lieutenant by Commander Emma Crowley (Barbara Eve Harris) and the CPD brass as part of the new
Chicago Police Superintendent's reorganization of the department that includes getting officers like him off the streets. However, before Hank could either
accept or decline the promotion, his son Justin was assaulted and later died of his injuries, causing Hank to go on a revenge mission using whatever means
necessary to find Justin's murderer. He takes the murderer to the silos, he makes him dig a hole and then kills him.
</item 2>

<item 3>
Dog with a Blog
The Voice of ``Stan ''(Stephen Full) is the James - Jennings family's new dog who blogs and talks. He keeps his secret of talking from Ellen and Bennett, and
the only people who know that Stan can talk are Avery, Tyler, Chloe, Karl, and Grandma James. Stan hates noisy pomeranians and has a deep love of poodles. It is
shown that Avery is his favorite child which is also based on the fact they talk to each other the most of the three kids. As shown in`` World of Woofcraft'',
he likes the game ``Realm of the Tower ''. Although at times he seems almost human, he is still a dog and has many dog qualities and is very sensitive about it.
Stan, while he does not like to admit it, is also part cat and blames the fact that his dog ancestor`` married'' his one cat ancestor because it was the 1970s.
Stan has a beloved toy monkey named Robert who is his companion. Grandma James found Robert while cleaning the family room and announced that the toy was so
disgustingly filthy, it was going straight to the trash.
</item 3>

<item 4>
Chow Hound
Chow Hound is a Looney Tunes (reissued as a Blue Ribbon Merrie Melodies in 1959) animated short directed by Chuck Jones and written by Michael Maltese. Released
June 16, 1951, the voices are performed by Mel Blanc, Bea Benaderet and John T. Smith.
</item 4>

<item 5>
Clarabelle Cow
Clarabelle Cow is a Disney fictional character within the Mickey Mouse universe of characters. Clarabelle Cow was created by Walt Disney and Ub Iwerks in 1928.
Clarabelle is one of Minnie Mouse's best friends and is usually depicted as the girlfriend of Horace Horsecollar, although she has also been paired with Goofy
occasionally (especially in the Super Goof comic book series). Clarabelle has remained a supporting character in the United States; only in Italy has she been
treated as a major character.
</item 5>

<item 6>
William Luxton
Luxton was a founder of the Winnipeg Humane Society. He served as chairman of the Winnipeg School Board from 1885-87.
</item 6>

<item 7>
Herbert (Family Guy)
John Herbert Family Guy character First appearance ``To Love and Die in Dixie ''Created by Seth MacFarlane Voiced by Mike Henry Information Full name John
Herbert Gender Male Occupation U.S Army Air force pilot in World War II Nationality American
</item 7>

<item 8>
Neil Patrick Harris
Neil Patrick Harris (born June 15, 1973) is an American actor, comedian, magician, and singer, known primarily for his comedy roles on television and his
dramatic and musical stage roles. On television, he is known for playing the title character on Doogie Howser, M.D. (1989 -- 1993), Barney Stinson on How I Met
Your Mother (2005 -- 2014, for which he was nominated for four Emmy Awards), and Count Olaf on A Series of Unfortunate Events (2017 onward).
</item 8>

<item 9>
Mickey Mouse
In the spring of 1928, Disney asked Ub Iwerks to start drawing up new character ideas. Iwerks tried sketches of various animals, such as dogs and cats, but none
of these appealed to Disney. A female cow and male horse were also rejected. They would later turn up as Clarabelle Cow and Horace Horsecollar. A male frog was
also rejected. It would later show up in Iwerks' own Flip the Frog series. Walt Disney got the inspiration for Mickey Mouse from a tame mouse at his desk at
Laugh - O - Gram Studio in Kansas City, Missouri. In 1925, Hugh Harman drew some sketches of mice around a photograph of Walt Disney. These inspired Ub Iwerks
to create a new mouse character for Disney. ``Mortimer Mouse ''had been Disney's original name for the character before his wife, Lillian, convinced him to
change it, and ultimately Mickey Mouse came to be. The actor Mickey Rooney claimed that, during his Mickey McGuire days, he met cartoonist Walt Disney at the
Warner Brothers studio, and that Disney was inspired to name Mickey Mouse after him.
</item 9>

<item 10>
Steve Smith (American Dad!)
Steven Anita ``Steve ''Smith is a fictional character in the animated television series American Dad!, voiced by Scott Grimes. He is Stan and Francine Smith's
only son and Hayley's younger brother as well as the youngest of the series' six main characters.
</item 10>

<item 11>
Humanism
This early group was democratically organised, with male and female members participating in the election of the leadership and promoted knowledge of the
sciences, philosophy, and the arts. The Ethical Culture movement was founded in 1876. The movement's founder, Felix Adler, a former member of the Free Religious
Association, conceived of Ethical Culture as a new religion that would retain the ethical message at the heart of all religions. Ethical Culture was religious
in the sense of playing a defining role in people's lives and addressing issues of ultimate concern.
</item 11>

<item 12>
Michael T. Scott
Michael T. Scott is an American comedy writer, animation director and creator of the Happy Fatties online cartoon series, which has been featured on several
notable web video sites including, YouTube, Dailymotion, Yahoo! Video, Openfilm, Animation World Network, Crackle, Aniboom, Funny or Die and Newgrounds.
</item 12>

<item 13>
A Distinguished Member of the Humane Society
A Distinguished Member of the Humane Society is an 1831 oil on canvas work by English painter Sir Edwin Henry Landseer depicting a Newfoundland dog. The
original was damaged in a flood whilst on loan to the Tate Gallery in 1928, and was returned to public view for the first time in 50 years after it was restored
in 2009.
</item 13>

<item 14>
Alfred E. Neuman
Alfred E. Neuman is the fictitious mascot and cover boy of the American humor magazine Mad. The character's face had drifted through U.S. iconography for
decades before being claimed by Mad editor Harvey Kurtzman in 1954 and later named by the magazine's second editor Al Feldstein in 1956. Since his debut in Mad,
Neuman's likeness has appeared on the cover of all but a handful of the magazine's 550 + issues, distinguished by jug ears, a missing front tooth, and one eye
lower than the other. His face is rarely seen in profile; he has virtually always been shown in front view, directly from behind, or in silhouette.
</item 14>

<item 15>
Dog with a Blog
Stan panicked and shouted Robert's name right in front of her, exposing his secret and making Grandma James faint. Stan is also very sensitive about being
called ``just a dog '', which Avery called him in the episode`` Stan Runs Away''. After a year of secretly writing a blog about his experiences with the family,
Avery, Chloe, and Tyler soon discover Stan's blog in ``The Kids Find Out Stan Blogs ''.
</item 15>

<item 16>
Barney Stinson
Barney Stinson is one of five main characters on How I Met Your Mother. He is a manipulative, oversexed businessman in his thirties who always wears a suit,
likes women with ``daddy issues ''and is frequently willing to offer his (sometimes hypocritical) opinion. Throughout the earlier seasons, Barney is a huge
womanizer, and has been described as a`` high - functioning sociopath'' by his best friend, Ted Mosby (Josh Radnor). Barney has a plethora of strategies and
rules designed to meet women, sleep with them, and discard them. Through several seasons of the show, four (4) of the main characters are couples, as Ted began
dating Robin Scherbatsky (Cobie Smulders) and Ted's roommate Marshall Eriksen (Jason Segel) becomes engaged and later married to Lily Aldrin (Alyson Hannigan).
This leaves Barney the only single character, and, according to Harris, Barney is ``resentful ''that the other characters have paired up. Later on, in season 5,
he dates Robin. They end up breaking up not long after, once they both realize they are making one another miserable.
</item 16>

<item 17>
Heather Morgan
Heather Morgan is an American actress and comedian. She was a cast member and writer on "The Dana Carvey Show", writing and performing such notable skits as
Jenny and First Ladies as Dogs, the latter being called "one of the two or three funniest things on the show" by writer and producer Robert Smigel. Morgan
wrote, produced and starred in the movie "Bark!" which was nominated for a Grand Jury Prize at the 2002 Sundance Film Festival. She is an alum of The
Groundlings.
</item 17>

<item 18>
The Vet's Daughter
"The Vet's Daughter" is the fictional tale of Alice Rowlands, the daughter of a South London veterinarian in the Edwardian era. Alice's father is a bully who
rules their repressed house through terror. Alice's frail mother dies and is swiftly replaced in the family home by her father's brash and sexually savvy new
girlfriend. The confusion and abuse heaped on Alice combined with her ultimate optimism lead to her discovering her own occult powers, with disastrous results.
The quality of the writing and of that "innocent eye which observes with childlike simplicity the most fantastic or the most ominous occurrence" was praised by
Graham Greene.
</item 18>

<item 19>
Mickey Mouse
Mickey Mouse is a funny animal cartoon character and the mascot of The Walt Disney Company. He was created by Walt Disney and Ub Iwerks at the Walt Disney
Studios in 1928. An anthropomorphic mouse who typically wears red shorts, large yellow shoes, and white gloves, Mickey is one of the world's most recognizable
characters.
</item 19>

<item 20>
Christopher Robin Milne
Christopher Robin Milne (21 August 1920 – 20 April 1996) was an English bookseller and the only son of author A. A. Milne. As a child, he was the basis of the
character Christopher Robin in his father's Winnie-the-Pooh stories and in two books of poems.
</item 20>
=== END ITEM id=7cb88e9ff652d92b ===
