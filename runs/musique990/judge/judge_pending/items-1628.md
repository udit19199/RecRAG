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

=== ITEM id=c3daf184d68b73f9 ===
Gold sentences and facts:
Sentence 0: For much of the region's history a patchwork of tribal rulers controlled most of the area. The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia. From the mid-18th century, imbued with the religious zeal of the Wahhabi Islamic movement, they became aggressively expansionist. Over the following 150 years, the extent of the Al Saud territory fluctuated. However, between 1902 and 1927, the Al Saud leader, Abdulaziz, carried out a series of wars of conquest which resulted in his establishing the Kingdom of Saudi Arabia in 1930.
  Fact 0.0: For much of the region's history, a patchwork of tribal rulers controlled most of the area.
  Fact 0.1: The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia.
  Fact 0.2: From the mid-18th century, the Al Saud were imbued with the religious zeal of the Wahhabi Islamic movement.
  Fact 0.3: From the mid-18th century, the Al Saud became aggressively expansionist.
  Fact 0.4: Over the following 150 years, the extent of the Al Saud territory fluctuated.
  Fact 0.5: Between 1902 and 1927, the Al Saud leader, Abdulaziz, carried out a series of wars of conquest.
  Fact 0.6: The wars of conquest resulted in Abdulaziz establishing the Kingdom of Saudi Arabia in 1930.
Sentence 1: Desalination is an artificial process by which saline water (generally sea water) is converted to fresh water.  The most common desalination processes are distillation and reverse osmosis.  Desalination is currently expensive compared to most alternative sources of water, and only a very small fraction of total human use is satisfied by desalination. It is usually only economically practical for high-valued uses (such as household and industrial uses) in arid areas. However, there is growth in desalination for agricultural use, and highly populated areas such as Singapore or California. The most extensive use is in the Persian Gulf.
  Fact 1.0: Desalination is an artificial process by which saline water (generally sea water) is converted to fresh water.
  Fact 1.1: The most common desalination processes are distillation and reverse osmosis.
  Fact 1.2: Desalination is currently expensive compared to most alternative sources of water.
  Fact 1.3: Only a very small fraction of total human use is satisfied by desalination.
  Fact 1.4: Desalination is usually only economically practical for high-valued uses (such as household and industrial uses) in arid areas.
  Fact 1.5: There is growth in desalination for agricultural use.
  Fact 1.6: Highly populated areas such as Singapore or California are seeing growth in desalination.
  Fact 1.7: The most extensive use of desalination is in the Persian Gulf.
Sentence 2: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 2.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 2.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 2.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 2.3: The Kingdom of Saudi Arabia lies north of Yemen.
  Fact 2.4: Saudi Arabia's extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal.
  Fact 2.5: The Kingdom of Saudi Arabia occupies 80% of the Arabian Peninsula.
  Fact 2.6: Most of Saudi Arabia's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 2.7: The Republic of Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 2.8: Because Saudi Arabia's boundaries are undefined, the exact size of the country remains unknown.
  Fact 2.9: The Saudi government estimates the kingdom's area at 2,217,949 square kilometres.
  Fact 2.10: Other reputable estimates of Saudi Arabia's area vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 2.11: Less than 1% of Saudi Arabia's total area is suitable for cultivation.
  Fact 2.12: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
Sentence 3: Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
  Fact 3.0: Subsequently, with the disgrace of 'Near East' in diplomatic and military circles, 'Middle East' prevailed.
  Fact 3.1: 'Near East' continues in some circles at the discretion of the defining agency or academic department.
  Fact 3.2: The Near East and the Middle East are not generally considered distinct regions as they were at their original definition.

Retrieved items:
<item 1>
Nile
It flows north through Tanzania, Lake Victoria, Uganda and South Sudan.  The Blue Nile begins at Lake Tana in Ethiopia and flows into Sudan from the southeast.
The two rivers meet just north of the Sudanese capital of Khartoum.The northern section of the river flows north almost entirely through the Sudanese desert to
Egypt, then ends in a large delta and flows into the Mediterranean Sea. Egyptian civilization and Sudanese kingdoms have depended on the river since ancient
times. Most of the population and cities of Egypt lie along those parts of the Nile valley north of Aswan, and nearly all the cultural and historical sites of
Ancient Egypt are found along river banks.
</item 1>

<item 2>
Egypt
With over 90 million inhabitants, Egypt is the most populous country in North Africa and the Arab World, the third-most populous in Africa (after Nigeria and
Ethiopia), and the fifteenth-most populous in the world. The great majority of its people live near the banks of the Nile River, an area of about 40,000 square
kilometres (15,000 sq mi), where the only arable land is found. The large regions of the Sahara desert, which constitute most of Egypt's territory, are sparsely
inhabited. About half of Egypt's residents live in urban areas, with most spread across the densely populated centres of greater Cairo, Alexandria and other
major cities in the Nile Delta.
</item 2>

<item 3>
Eritrea
Eritrea (/ ˌɛrɪˈtreɪ. ə / or / ˌɛrɪˈtriːə /; Tigrinya: ኤርትራ, listen (help info)), officially the State of Eritrea, is a country in the Horn of Africa, with its
capital at Asmara. It is bordered by Sudan in the west, Ethiopia in the south, and Djibouti in the southeast. The northeastern and eastern parts of Eritrea have
an extensive coastline along the Red Sea. The nation has a total area of approximately 117,600 km (45,406 sq mi), and includes the Dahlak Archipelago and
several of the Hanish Islands. Its toponym Eritrea is based on the Greek name for the Red Sea (Ἐρυθρὰ Θάλασσα Erythra Thalassa), which was first adopted for
Italian Eritrea in 1890.
</item 3>

<item 4>
Dornbusch (Hiddensee)
The Dornbusch is a region of low rolling hills in the northern part of the German Baltic Sea island of Hiddensee. It consists mainly of ice age depositions,
that were left behind after the glacier thawed. It is one of three island cores of the Hiddensee responsible for the emergence of the lowland.
</item 4>

<item 5>
Territorial waters
Territorial waters or a territorial sea, as defined by the 1982 United Nations Convention on the Law of the Sea, is a belt of coastal waters extending at most
12 nautical miles (22.2 km; 13.8 mi) from the baseline (usually the mean low - water mark) of a coastal state. The territorial sea is regarded as the sovereign
territory of the state, although foreign ships (civilian) are allowed innocent passage through it, or transit passage for straits; this sovereignty also extends
to the airspace over and seabed below. Adjustment of these boundaries is called, in international law, maritime delimitation.
</item 5>

<item 6>
Egypt
Egypt has one of the longest histories of any modern country, arising in the tenth millennium BC as one of the world's first nation states. Considered a cradle
of civilisation, Ancient Egypt experienced some of the earliest developments of writing, agriculture, urbanisation, organised religion and central government.
Iconic monuments such as the Giza Necropolis and its Great Sphinx, as well the ruins of Memphis, Thebes, Karnak, and the Valley of the Kings, reflect this
legacy and remain a significant focus of archaeological study and popular interest worldwide. Egypt's rich cultural heritage is an integral part of its national
identity, having endured, and at times assimilated, various foreign influences, including Greek, Persian, Roman, Arab, Ottoman, and European. Although
Christianised in the first century of the Common Era, it was subsequently Islamised due to the Islamic conquests of the seventh century.
</item 6>

<item 7>
Nawabs of Bengal and Murshidabad
After the defeat at Battle of Buxar and grant of the Diwani (revenue collection) of Bengal by the then Mughal Emperor Shah Alam II, to the British East India
Company in August 1765 and the appointment of Warren Hastings by the East India Company as their first Governor General of Bengal in 1773, the Nawabs authority
became restricted. By 1773, British East India company asserted much authority and formed the Bengal Presidency over areas ruled by the Nawabs i.e. the Bengal
subah, along with some other regions and abolished the system of Dual Government. In 1793 (during Nawab Mubarak ud - Daulah's reign), the Nizamat (military
power, civil and criminal justice) was abolished, British East India company thus annexed this former Mughal province as part of their empire and took complete
control of the region, and the Nawabs of Bengal became mere pensioners of the British East India Company. All the Diwan offices except the Diwan Ton were also
abolished.
</item 7>

<item 8>
Saudi Arabia
The area of modern - day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd and parts of Eastern Arabia (Al - Ahsa) and Southern Arabia
('Asir). The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud. He united the four regions into a single state through a series of conquests beginning in
1902 with the capture of Riyadh, the ancestral home of his family, the House of Saud. Saudi Arabia has since been an absolute monarchy, effectively a hereditary
dictatorship governed along Islamic lines. The ultraconservative Wahhabi religious movement within Sunni Islam has been called ``the predominant feature of
Saudi culture '', with its global spread largely financed by the oil and gas trade. Saudi Arabia is sometimes called`` the Land of the Two Holy Mosques'' in
reference to Al - Masjid al - Haram (in Mecca) and Al - Masjid an - Nabawi (in Medina), the two holiest places in Islam. As of 2013, the state had a total
population of 28.7 million, of which 20 million were Saudi nationals and 8 million were foreigners.
</item 8>

<item 9>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 9>

<item 10>
Ottoman Empire
The economic structure of the Empire was defined by its geopolitical structure. The Ottoman Empire stood between the West and the East, thus blocking the land
route eastward and forcing Spanish and Portuguese navigators to set sail in search of a new route to the Orient. The Empire controlled the spice route that
Marco Polo once used. When Vasco da Gama bypassed Ottoman controlled routes and established direct trade links with India in 1498, and Christopher Columbus
first journeyed to the Bahamas in 1492, the Ottoman Empire was at its zenith.
</item 10>

<item 11>
Gamal Abdel Nasser
Simultaneous with Israel's February raid, the Baghdad Pact was formed between some regional allies of the UK. Nasser considered the Baghdad Pact a threat to his
efforts to eliminate British military influence in the Middle East, and a mechanism to undermine the Arab League and "perpetuate [Arab] subservience to Zionism
and [Western] imperialism". Nasser felt that if he was to maintain Egypt's regional leadership position he needed to acquire modern weaponry to arm his
military. When it became apparent to him that Western countries would not supply Egypt under acceptable financial and military terms, Nasser turned to the
Eastern Bloc and concluded a US$320,000,000 armaments agreement with Czechoslovakia on 27 September. Through the Czechoslovakian arms deal, the balance of power
between Egypt and Israel was more or less equalized and Nasser's role as the Arab leader defying the West was enhanced.
</item 11>

<item 12>
Chott Melrhir
Chott Melrhir () also known as Chott Melghir or Chott Melhir is an endorheic salt lake in northeastern Algeria. It the westernmost part of a series of
depressions, which extend from the Gulf of Gabès into the Sahara. They were created between Miocene and Early Pleistocene as a result of compression
accompanying the formation of the Atlas Mountains. With the maximum area of about , Chott Melrhir is the largest lake in Algeria. It lies almost entirely below
the sea level and contains the lowest point in Algeria, . Its size varies over the year and is usually larger than from east to west. The nearby cities are
Biskra (60 km north-east), El Oued and Touggourt (85 km south).
</item 12>

<item 13>
Ashkenazi Jews
Historical records show evidence of Jewish communities north of the Alps and Pyrenees as early as the 8th and 9th century. By the 11th century Jewish settlers,
moving from southern European and Middle Eastern centers, appear to have begun to settle in the north, especially along the Rhine, often in response to new
economic opportunities and at the invitation of local Christian rulers. Thus Baldwin V, Count of Flanders, invited Jacob ben Yekutiel and his fellow Jews to
settle in his lands; and soon after the Norman Conquest of England, William the Conqueror likewise extended a welcome to continental Jews to take up residence
there. Bishop Rüdiger Huzmann called on the Jews of Mainz to relocate to Speyer. In all of these decisions, the idea that Jews had the know-how and capacity to
jump-start the economy, improve revenues, and enlarge trade seems to have played a prominent role. Typically Jews relocated close to the markets and churches in
town centres, where, though they came under the authority of both royal and ecclesiastical powers, they were accorded administrative autonomy.
</item 13>

<item 14>
History of South Sudan
The lack of formal authority was filled in the 1850s by a set of powerful merchant princes. In the east Muhammad Ahmad al-Aqqad controlled much land, but the
most powerful was Al-Zubayr Rahma Mansur who came to control the Bahr el Ghazal and other parts of South Sudan. Al-Zubayr was a merchant from Khartoum, who
hired his own private army and marched south.
</item 14>

<item 15>
Opening of the North Atlantic Ocean
Rocks from the North Atlantic Igneous Province have been found in Greenland, the Irminger Basin, Faroe Islands, Vøring Plateau (off Norway), Faroe - Shetland
Basin, Hebrides, Outer Moray Firth and Denmark. The supercontinent known as Pangea existed during the late Paleozoic and early Mesozoic eras and began to rift
around 200 million years ago. Pangea had three major phases of breakup. The first major phase began in the Early - Middle Jurassic, taking place between North
America and Africa. The second major phase of breakup began in the Early Cretaceous. The South Atlantic Ocean opened around 140 million years ago as Africa
separated from South America, and about the same time, India separated from Antarctica and Australia, forming the central Indian Ocean. The final major phase of
breakup occurred in the early Cenozoic, as Laurentia separated from Eurasia. As the two plates broke free from each other, the Atlantic Ocean continued to
expand.
</item 15>

<item 16>
Territory of the Saar Basin
The Territory of the Saar Basin (, ; ) was a region of Germany occupied and governed by the United Kingdom and France from 1920 to 1935 under a League of
Nations mandate. It had its own flag (adopted on July 28, 1920): a blue, white, and black horizontal tricolour. The blue and white stood for Bavaria, and white
and black for Prussia, out of whose lands the Saar Territory was formed. Initially, the occupation was under the auspices of the Treaty of Versailles. Its
population in 1933 was 812,000, and its capital was Saarbrücken. The territory closely corresponds with the modern German state of Saarland, but was slightly
smaller in area. After a plebiscite was held in 1935, it was returned to Germany.
</item 16>

<item 17>
Middle Ages
The Islamic conquests reached their peak in the mid-8th century. The defeat of Muslim forces at the Battle of Poitiers in 732 led to the reconquest of southern
France by the Franks, but the main reason for the halt of Islamic growth in Europe was the overthrow of the Umayyad dynasty and its replacement by the Abbasid
dynasty. The Abbasids moved their capital to Baghdad and were more concerned with the Middle East than Europe, losing control of sections of the Muslim lands.
Umayyad descendants took over the Iberian Peninsula, the Aghlabids controlled North Africa, and the Tulunids became rulers of Egypt. By the middle of the 8th
century, new trading patterns were emerging in the Mediterranean; trade between the Franks and the Arabs replaced the old Roman patterns of trade. Franks traded
timber, furs, swords and slaves in return for silks and other fabrics, spices, and precious metals from the Arabs.
</item 17>

<item 18>
Egypt
The Byzantines were able to regain control of the country after a brief Sasanian Persian invasion early in the 7th century amidst the Byzantine–Sasanian War of
602–628 during which they established a new short-lived province for ten years known as Sasanian Egypt, until 639–42, when Egypt was invaded and conquered by
the Islamic Empire by the Muslim Arabs. When they defeated the Byzantine Armies in Egypt, the Arabs brought Sunni Islam to the country. Early in this period,
Egyptians began to blend their new faith with indigenous beliefs and practices, leading to various Sufi orders that have flourished to this day. These earlier
rites had survived the period of Coptic Christianity.
</item 18>

<item 19>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 19>

<item 20>
Arabian Peninsula
Before the modern era, it was divided into four distinct regions: Hejaz (Tihamah), Najd (Al - Yamama), Southern Arabia (Hadhramaut) and Eastern Arabia. Hejaz
and Najd make up most of Saudi Arabia. Southern Arabia consists of Yemen and some parts of Saudi Arabia (Najran, Jizan, Asir) and Oman (Dhofar). Eastern Arabia
consists of the entire coastal strip of the Persian Gulf.
</item 20>

<item 21>
Al Kawd
Al Kawd is a town in south-western Yemen, near Zinjibar. It is located in the Abyan Governorate and lies on the Gulf of Aden, approximately 40 kilometres by
road east of Aden. The Wadi Bana, a major river of Yemen flows into the sea to the east of the town.
</item 21>

<item 22>
Near East
Parallel with the growth of specialized agencies for conducting or supporting statescraft in the second half of the 20th century has been the collection of
resources for scholarship and research typically in university settings. Most universities teaching the liberal arts have library and museum collections. These
are not new; however, the erection of these into "centres" of national and international interest in the second half of the 20th century have created larger
databases not available to the scholars of the past. Many of these focus on the Ancient Near East or Near East in the sense of Ancient Near East.
</item 22>

<item 23>
Middle Ages
As Western Europe witnessed the formation of new kingdoms, the Eastern Roman Empire remained intact and experienced an economic revival that lasted into the
early 7th century. There were fewer invasions of the eastern section of the empire; most occurred in the Balkans. Peace with Persia, the traditional enemy of
Rome, lasted throughout most of the 5th century. The Eastern Empire was marked by closer relations between the political state and Christian Church, with
doctrinal matters assuming an importance in eastern politics that they did not have in Western Europe. Legal developments included the codification of Roman
law; the first effort—the Theodosian Code—was completed in 438. Under Emperor Justinian (r. 527–565), another compilation took place—the Corpus Juris Civilis.
Justinian also oversaw the construction of the Hagia Sophia in Constantinople and the reconquest of North Africa from the Vandals and Italy from the Ostrogoths,
under Belisarius (d. 565). The conquest of Italy was not complete, as a deadly outbreak of plague in 542 led to the rest of Justinian's reign concentrating on
defensive measures rather than further conquests.
</item 23>

<item 24>
Ogaden War
As Somalia gained military strength, Ethiopia grew weaker. In September 1974, Emperor Haile Selassie had been overthrown by the Derg (the military council),
marking a period of turmoil. The Derg quickly fell into internal conflict to determine who would have primacy. Meanwhile, various anti-Derg as well as
separatist movements began throughout the country. The regional balance of power now favoured Somalia.
</item 24>

<item 25>
Amman Governorate
The Amman Governorate has the largest population of the 12 governorates of Jordan. It borders Zarqa Governorate to the north and north east, the governorates of
Balqa and Madaba to the west, Karak and Ma'an governorates to the south. It also shares an international border with Saudi Arabia from the east.
</item 25>

<item 26>
Water supply and sanitation in South Africa
Total annual water withdrawal was estimated at 12.5 km3 in 2000, of which about 17% was for municipal water use. In the northern parts of the country, both
surface water and groundwater resources are nearly fully developed and utilised. In the well - watered southeastern regions of the country significant
undeveloped and little - used resources exist. The Gauteng area around Johannesburg, which is very water scarce, receives water from various dams in the area
such as the Vaal Dam and imports water from the Orange River system through the Lesotho Highlands Water Project, in particular from the Katse Dam. Cape Town
receives its drinking water from an extensive system of rivers and dams, including the Berg River Dam.
</item 26>

<item 27>
An-Nekhel Fortress
The Fortress of an-Nekhel is a Ksar (castle) located in the Nekhel Municipality of the Sinai Peninsula in Egypt. It holds a strategic location at the exact
center of the peninsula. Excavations at the site have revealed remains dating from Ancient Egypt. It has historically been an important stop and staging ground
for Muslim pilgrims undertaking the Hajj or Umra, holy Muslim pilgrimages.
</item 27>

<item 28>
Palestinian territories
Palestinian territories and occupied Palestinian territories (OPT or oPt) are terms often used to describe the West Bank (including East Jerusalem) and the Gaza
Strip, which are occupied or otherwise under the control of Israel. Israeli governments have maintained that the area involved is within territorial dispute.
The extent of the territories, while subject to future negotiations, have frequently been defined by the Green Line.
</item 28>

<item 29>
Eldol
Eldol () is a legendary king of Britain in Geoffrey of Monmouth's c. 1136 work "Historia Regum Britanniae" ("The History of the Kings of Britain").
</item 29>

<item 30>
East Prussia
Because the duchy was outside of the core Holy Roman Empire, the prince-electors of Brandenburg were able to proclaim themselves King of Prussia beginning in
1701. After the annexation of most of western Royal Prussia in the First Partition of the Polish-Lithuanian Commonwealth in 1772, eastern (ducal) Prussia was
connected by land with the rest of the Prussian state and was reorganized as a province the following year (1773). Between 1829 and 1878, the Province of East
Prussia was joined with West Prussia to form the Province of Prussia.
</item 30>

<item 31>
Deuteronilus Mensae
Deuteronilus Mensae is a region on Mars 937 km across and centered at . It covers 344°–325° West and 40°–48° North. Deuteronilus region lies just to the north
of Arabia Terra and is included in the Ismenius Lacus quadrangle. It is along the dichotomy boundary, that is between the old, heavily cratered southern
highlands and the low plains of the northern hemisphere. The region contains flat-topped knobby terrain that may have been formed by glaciers at some time in
the past. Deuteronilus Mensae is to the immediate west of Protonilus Mensae and Ismeniae Fossae. Glaciers persist in the region in modern times, with at least
one glacier estimated to have formed as recently as 100,000 to 10,000 years ago. Recent evidence from the radar on the Mars Reconnaissance Orbiter has shown
that parts of Deuteronilus Mensae do indeed contain ice.
</item 31>

<item 32>
Shamal (wind)
A shamal (, 'north') is a northwesterly wind blowing over Iraq and the Persian Gulf states (including Saudi Arabia and Kuwait), often strong during the day, but
decreasing at night. This weather effect occurs anywhere from once to several times a year, mostly in summer but sometimes in winter. The resulting wind
typically creates large sandstorms that impact Iraq, most sand having been picked up from Jordan and Syria.
</item 32>

<item 33>
Arabian Sea
The Arabian Sea is a region of the northern Indian Ocean bounded on the northeast and east by the Indian Peninsula on the west by Somalia and the Arabian
Peninsula, on the north by Pakistan and Iran and on the South by the Maldives. Historically the sea has been known by other names including the Erythraean Sea
and the Persian Sea. Its total area is 3,862,000 km (1,491,000 sq mi) and its maximum depth is 4,652 metres (15,262 ft). The Gulf of Aden is in the southwest,
connecting the Arabian Sea to the Red Sea through the strait of Bab - el - Mandeb, and the Gulf of Oman is in the northwest, connecting it to the Persian Gulf.
</item 33>

<item 34>
Lake Manzala
Lake Manzala ( "baḥīrat manzala"), also Manzaleh, is a brackish lake, sometimes called a lagoon, in northeastern Egypt on the Nile Delta near Port Said and a
few miles from the ancient ruins at Tanis. It is the largest of the northern deltaic lakes of Egypt. As of 2008 it is 47 km long and 30 km wide.
</item 34>

<item 35>
Greece
Phytogeographically, Greece belongs to the Boreal Kingdom and is shared between the East Mediterranean province of the Mediterranean Region and the Illyrian
province of the Circumboreal Region. According to the World Wide Fund for Nature and the European Environment Agency, the territory of Greece can be subdivided
into six ecoregions: the Illyrian deciduous forests, Pindus Mountains mixed forests, Balkan mixed forests, Rhodope montane mixed forests, Aegean and Western
Turkey sclerophyllous and mixed forests and Crete Mediterranean forests.
</item 35>

<item 36>
Valens Aqueduct
The Valens Aqueduct ( or "Bozdoğan Kemeri", meaning "Aqueduct of the Grey Falcon"; , "Agōgós tou hýdatos", meaning simply "aqueduct") is a Roman aqueduct which
was the major water-providing system of the Eastern Roman capital of Constantinople (modern Istanbul, Turkey). Completed by Roman Emperor Valens in the late 4th
century AD, it was maintained and used by the Byzantines and later the Ottomans, and remains one of the most important landmarks of the city.
</item 36>

<item 37>
Jidda Island
Jidda Islands () are a group of 3 small uninhabited islets in Bahrain. It lies to the west of Bahrain Island and just north of Umm an Nasan in Persian Gulf.
They lie west of the capital, Manama, on Bahrain Island.
</item 37>

<item 38>
Geography of the United States
The Great Basin and Columbia Plateau (the Intermontane Plateaus) are arid or semiarid regions that lie in the rain shadow of the Cascades and Sierra Nevada.
Precipitation averages less than 15 inches (38 cm). The Southwest is a hot desert, with temperatures exceeding 100 °F (37.8 °C) for several weeks at a time in
summer. The Southwest and the Great Basin are also affected by the monsoon from the Gulf of California from July to September, which brings localized but often
severe thunderstorms to the region.
</item 38>

<item 39>
Al Lith
Al Lith () is a city in the Tihamah region on the coast of the Red Sea south west of the holy city of Mecca. It is the fifth largest city in population in
Makkah Province, and it is one of the large sea ports of the Kingdom of Saudi Arabia on the Red Sea, and Miqat Yalamlam is located north of it. The estimated
population of Al Lith is over 72,000 people.
</item 39>

<item 40>
Hellenistic period
Modern interpretations see this period as a civil war between Hellenized and orthodox forms of Judaism. Out of this revolt was formed an independent Jewish
kingdom known as the Hasmonaean Dynasty, which lasted from 165 BCE to 63 BCE. The Hasmonean Dynasty eventually disintegrated in a civil war, which coincided
with civil wars in Rome. The last Hasmonean ruler, Antigonus II Mattathias, was captured by Herod and executed in 37 BCE. In spite of originally being a revolt
against Greek overlordship, the Hasmonean kingdom and also the Herodian kingdom which followed gradually became more and more hellenized. From 37 BCE to 6 CE,
the Herodian dynasty, Jewish-Roman client kings, ruled Judea. Herod the Great considerably enlarged the Temple (see Herod's Temple), making it one of the
largest religious structures in the world. The style of the enlarged temple and other Herodian architecture shows significant Hellenistic architectural
influence.
</item 40>

<item 41>
Banu Amela
They trace their genealogy back to Amela bin Saba'a bin Yashjeb bin Ya'arib bin Qahtan who left Yemen after the fourth destruction of the Marib Dam around 200
B.C. They dwelled in Jordan and Syria settling the southern highlands and eastern valley of modern Lebanon.
</item 41>

<item 42>
Eswatini
A small, landlocked kingdom, Swaziland is bordered in the North, West and South by the Republic of South Africa and by Mozambique in the East. Swaziland has a
land area of 17,364 km2. Swaziland has four separate geographical regions. These run from North to South and are determined by altitude. Swaziland is located at
approximately 26°30'S, 31°30'E. Swaziland has a wide variety of landscapes, from the mountains along the Mozambican border to savannas in the east and rain
forest in the northwest. Several rivers flow through the country, such as the Great Usutu River.
</item 42>

<item 43>
The World (archipelago)
The World or The World Islands, (Arabic: جزر العالم; "Juzur al-Ālam") is an artificial archipelago of various small islands constructed in the rough shape of a
world map, located in the waters of the Persian Gulf, off the coast of Dubai, United Arab Emirates. The World islands are composed mainly of sand dredged from
Dubai's shallow coastal waters, and are one of several artificial island developments in Dubai. The World's developer is Nakheel Properties, and the project was
originally conceived by Sheikh Mohammed bin Rashid Al Maktoum, the ruler of Dubai. The actual construction was done by two Dutch (joint venture) specialist
companies, Van Oord and Boskalis. The same companies also created the Palm Jumeirah.
</item 43>

<item 44>
Arab Islamic Republic
The Arab Islamic Republic ( "") was a proposed unification of Tunisia and Libya in 1974, agreed upon by Libyan head of state Muammar Gaddafi and Tunisian
President Habib Bourguiba. Additional countries — Morocco and Algeria — were later included in the proposal, which was never implemented.
</item 44>

<item 45>
Palermo
As the Roman Empire was falling apart, Palermo fell under the control of several Germanic tribes. The first were the Vandals in 440 AD under the rule of their
king Geiseric. The Vandals had occupied all the Roman provinces in North Africa by 455 establishing themselves as a significant force. They acquired Corsica,
Sardinia and Sicily shortly afterwards. However, they soon lost these newly acquired possessions to the Ostrogoths. The Ostrogothic conquest under Theodoric the
Great began in 488; Theodoric supported Roman culture and government unlike the Germanic Goths. The Gothic War took place between the Ostrogoths and the Eastern
Roman Empire, also known as the Byzantine Empire. Sicily was the first part of Italy to be taken under control of General Belisarius who was commissioned by
Eastern Emperor. Justinian I solidified his rule in the following years.
</item 45>

<item 46>
Oxyrhynchus
For more than 1000 years, the inhabitants of Bahnasa dumped garbage at a series of sites out in the desert sands beyond the town limits. The fact that the town
was built on a canal rather than on the Nile itself was important, because this meant that the area did not flood every year with the rising of the river, as
did the districts along the riverbank. When the canals dried up, the water table fell and never rose again. The area west of the Nile has virtually no rain, so
the garbage dumps of Oxyrhynchus were gradually covered with sand and were forgotten for another 1000 years.
</item 46>

<item 47>
Middle Ages
Depopulation, deurbanisation, invasion, and movement of peoples, which had begun in Late Antiquity, continued in the Early Middle Ages. The barbarian invaders,
including various Germanic peoples, formed new kingdoms in what remained of the Western Roman Empire. In the 7th century, North Africa and the Middle East—once
part of the Eastern Roman Empire—came under the rule of the Caliphate, an Islamic empire, after conquest by Muhammad's successors. Although there were
substantial changes in society and political structures, the break with Antiquity was not complete. The still-sizeable Byzantine Empire survived in the east and
remained a major power. The empire's law code, the Code of Justinian, was rediscovered in Northern Italy in 1070 and became widely admired later in the Middle
Ages. In the West, most kingdoms incorporated the few extant Roman institutions. Monasteries were founded as campaigns to Christianise pagan Europe continued.
The Franks, under the Carolingian dynasty, briefly established the Carolingian Empire during the later 8th and early 9th century.
</item 47>

<item 48>
Armenia
During the late 6th century BC, the first geographical entity that was called Armenia by neighboring populations was established under the Orontid Dynasty
within the Achaemenid Empire, as part of the latters' territories. The kingdom became fully sovereign from the sphere of influence of the Seleucid Empire in 190
BC under King Artaxias I and begun the rule of the Artaxiad dynasty. Armenia reached its height between 95 and 66 BC under Tigranes the Great, becoming the most
powerful kingdom of its time east of the Roman Republic.
</item 48>

<item 49>
Splash Kingdom Waterpark
Splash Kingdom Waterpark (formerly known as Pharaoh's Lost Kingdom) is an Egyptian-beach themed water park, trampoline park, and concert venue located in
Redlands, California, United States. Splash Kingdom is the largest water park in the Inland Empire. The park is known for having the world's tallest enclosed
body-flume waterslide, and the world's tallest free-standing water slide tower. Splash Kingdom also has a Fun Park which includes three race cart tracks, bumper
boats, and mini golf. The park also boasts a concert amphitheater, sports bar, and arcade.
</item 49>

<item 50>
Ottoman Empire
The Ottoman Navy vastly contributed to the expansion of the Empire's territories on the European continent. It initiated the conquest of North Africa, with the
addition of Algeria and Egypt to the Ottoman Empire in 1517. Starting with the loss of Greece in 1821 and Algeria in 1830, Ottoman naval power and control over
the Empire's distant overseas territories began to decline. Sultan Abdülaziz (reigned 1861–1876) attempted to reestablish a strong Ottoman navy, building the
largest fleet after those of Britain and France. The shipyard at Barrow, England, built its first submarine in 1886 for the Ottoman Empire.
</item 50>

<item 51>
Cotton
Since cotton is somewhat salt and drought tolerant, this makes it an attractive crop for arid and semiarid regions. As water resources get tighter around the
world, economies that rely on it face difficulties and conflict, as well as potential environmental problems. For example, improper cropping and irrigation
practices have led to desertification in areas of Uzbekistan, where cotton is a major export. In the days of the Soviet Union, the Aral Sea was tapped for
agricultural irrigation, largely of cotton, and now salination is widespread.
</item 51>

<item 52>
Israel
Since the existence of the earliest Jewish diaspora, many Jews have aspired to return to "Zion" and the "Land of Israel", though the amount of effort that
should be spent towards such an aim was a matter of dispute. The hopes and yearnings of Jews living in exile are an important theme of the Jewish belief system.
After the Jews were expelled from Spain in 1492, some communities settled in Palestine. During the 16th century, Jewish communities struck roots in the Four
Holy Cities—Jerusalem, Tiberias, Hebron, and Safed—and in 1697, Rabbi Yehuda Hachasid led a group of 1,500 Jews to Jerusalem. In the second half of the 18th
century, Eastern European opponents of Hasidism, known as the Perushim, settled in Palestine.
</item 52>

<item 53>
Water resources
Desalination is an artificial process by which saline water (generally sea water) is converted to fresh water.  The most common desalination processes are
distillation and reverse osmosis.  Desalination is currently expensive compared to most alternative sources of water, and only a very small fraction of total
human use is satisfied by desalination. It is usually only economically practical for high-valued uses (such as household and industrial uses) in arid areas.
However, there is growth in desalination for agricultural use, and highly populated areas such as Singapore or California. The most extensive use is in the
Persian Gulf.
</item 53>

<item 54>
Geography of Saudi Arabia
The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen.
Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The
kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly
two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size
of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and
2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the
towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
</item 54>

<item 55>
Adaba (woreda)
Adaba is one of the woredas in the Oromia Region of Ethiopia; it shares the name of its administrative center, Adaba. Part of the West Arsi Zone, Adaba is
bordered on the southwest by Nensebo, on the west by Dodola, on the northwest by the Shabelle River which separates it from the Gedeb Asasa, and on the east and
south by Bale Zone.
</item 55>

<item 56>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 56>

<item 57>
East Jersey
The Province of East Jersey, along with the Province of West Jersey, between 1674 and 1702 in accordance with the Quintipartite Deed were two distinct political
divisions of the Province of New Jersey, which became the U.S. state of New Jersey. The two provinces were amalgamated in 1702. East Jersey's capital was
located at Perth Amboy. Determination of an exact location for a border between West Jersey and East Jersey was often a matter of dispute.
</item 57>

<item 58>
Portugal
After defeating the Visigoths in only a few months, the Umayyad Caliphate started expanding rapidly in the peninsula. Beginning in 711, the land that is now
Portugal became part of the vast Umayyad Caliphate's empire of Damascus, which stretched from the Indus river in the Indian sub-continent (now Pakistan) up to
the South of France, until its collapse in 750. That year the west of the empire gained its independence under Abd-ar-Rahman I with the establishment of the
Emirate of Córdoba. After almost two centuries, the Emirate became the Caliphate of Córdoba in 929, until its dissolution a century later in 1031 into no less
than 23 small kingdoms, called Taifa kingdoms.
</item 58>

<item 59>
Israel
Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎
Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The
country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea.
</item 59>

<item 60>
Near East
The U.S. Agency for International Development (USAID), an independent agency under the Department of State established in place of the Marshall Plan for the
purpose of determining and distributing foreign aid, does not use the term Near East. Its definition of Middle East corresponds to that of the State Department,
which officially prefers the term Near East.
</item 60>

<item 61>
History of Germany
The concept of Germany as a distinct region in central Europe can be traced to Roman commander Julius Caesar, who referred to the unconquered area east of the
Rhine as Germania, thus distinguishing it from Gaul (France), which he had conquered. The victory of the Germanic tribes in the Battle of the Teutoburg Forest
(AD 9) prevented annexation by the Roman Empire, although the Roman provinces of Germania Superior and Germania Inferior were established along the Rhine.
Following the Fall of the Western Roman Empire, the Franks conquered the other West Germanic tribes. When the Frankish Empire was divided among Charlemagne's
heirs in 843, the eastern part became East Francia. In 962, Otto I became the first emperor of the Holy Roman Empire, the medieval German state.
</item 61>

<item 62>
Israel
It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of
Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It
contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the
self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally
unrecognized.[note 1]
</item 62>

<item 63>
Swedish Livonia
Swedish Livonia () was a dominion of the Swedish Empire from 1629 until 1721. The territory, which constituted the southern part of modern Estonia (including
the island of Ösel ceded by Denmark after the Treaty of Brömsebro) and the northern part of modern Latvia (the Vidzeme region), represented the conquest of the
major part of the Polish-Lithuanian Duchy of Livonia during the 1600–1629 Polish-Swedish War. Parts of Livonia and the city of Riga were under Swedish control
as early as 1621 and the situation was formalized in Truce of Altmark 1629, but the whole territory was not ceded formally until the Treaty of Oliva in 1660.
The minority part of the Wenden Voivodeship retained by the Polish–Lithuanian Commonwealth was renamed the Inflanty Voivodeship (""Livonian Principality""),
which today corresponds to the Latgale region of Latvia.
</item 63>

<item 64>
Mediterranean Basin
In biogeography, the Mediterranean Basin  (also known as the Mediterranean region or sometimes Mediterranea) is the region of lands around the Mediterranean Sea
that have a Mediterranean climate, with mild, rainy winters and hot, dry summers, which supports characteristic Mediterranean forests, woodlands, and scrub
vegetation.
</item 64>

<item 65>
Doha
Doha (Arabic: الدوحة ‎ ‎, ad - Dawḥa or ad - Dōḥa, pronounced (addawħa), literally in MSA: ``the big tree '', locally:`` rounded bays'') is the capital city and
most populous city of the State of Qatar. Doha has a population of 1,351,000 in a city proper with the population close to 1.5 million. The city is located on
the coast of the Persian Gulf in the east of the country. It is Qatar's fastest growing city, with over 50% of the nation's population living in Doha or its
surrounding suburbs, and it is also the economic center of the country.
</item 65>

<item 66>
Modern history
The development of New Imperialism saw the conquest of nearly all eastern hemisphere territories by colonial powers. The commercial colonization of India
commenced in 1757, after the Battle of Plassey, when the Nawab of Bengal surrendered his dominions to the British East India Company, in 1765, when the Company
was granted the diwani, or the right to collect revenue, in Bengal and Bihar, or in 1772, when the Company established a capital in Calcutta, appointed its
first Governor-General, Warren Hastings, and became directly involved in governance.
</item 66>

<item 67>
Rajasthan
The northwestern portion of Rajasthan is generally sandy and dry. Most of this region are covered by the Thar Desert which extends into adjoining portions of
Pakistan. The Aravalli Range does not intercept the moisture-giving southwest monsoon winds off the Arabian Sea, as it lies in a direction parallel to that of
the coming monsoon winds, leaving the northwestern region in a rain shadow. The Thar Desert is thinly populated; the town of Jodhpur is the largest city in the
desert and known as the gateway of thar desert. The desert has some major districts like Jodhpur, Jaisalmer, Barmer, Bikaner and Nagour. This area is also
important defence point of view. Jodhpur airbase is Indias largest airbase and military, BSF bases are also situated here. A single civil airport is also
situated in Jodhpur. The Northwestern thorn scrub forests lie in a band around the Thar Desert, between the desert and the Aravallis. This region receives less
than 400 mm of rain in an average year.
</item 67>

<item 68>
Near East
One such institution is the Centre for the Study of Ancient Documents (CSAD) founded by and located centrally at Oxford University, Great Britain. Among its
many activities CSAD numbers "a long-term project to create a library of digitised images of Greek inscriptions." These it arranges by region. The Egypt and the
Near East region besides Egypt includes Cyprus, Persia and Afghanistan but not Asia Minor (a separate region).
</item 68>

<item 69>
Israel
Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل
‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon
to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and
Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel
Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally.
</item 69>

<item 70>
Hellenistic period
During the Hellenistic period the importance of Greece proper within the Greek-speaking world declined sharply. The great centers of Hellenistic culture were
Alexandria and Antioch, capitals of Ptolemaic Egypt and Seleucid Syria respectively. The conquests of Alexander greatly widened the horizons of the Greek world,
making the endless conflicts between the cities which had marked the 5th and 4th centuries BC seem petty and unimportant. It led to a steady emigration,
particularly of the young and ambitious, to the new Greek empires in the east. Many Greeks migrated to Alexandria, Antioch and the many other new Hellenistic
cities founded in Alexander's wake, as far away as modern Afghanistan and Pakistan.
</item 70>

<item 71>
Partition of the Ottoman Empire
On the Arabian Peninsula, the Arabs were able to establish a number of independent states. In 1916 Hussein bin Ali, Sharif of Mecca, established the Kingdom of
Hejaz, while the Emirate of Riyadh was transformed into the Sultanate of Nejd. In 1926 the Kingdom of Nejd and Hejaz was formed, which in 1932 became the
kingdom of Saudi Arabia. The Mutawakkilite Kingdom of Yemen became independent in 1918, while the Arab States of the Persian Gulf became de facto British
protectorates, with some internal autonomy.
</item 71>

<item 72>
Israel
The following day, the armies of four Arab countries—Egypt, Syria, Transjordan and Iraq—entered what had been British Mandatory Palestine, launching the 1948
Arab–Israeli War; Contingents from Yemen, Morocco, Saudi Arabia and Sudan joined the war. The apparent purpose of the invasion was to prevent the establishment
of the Jewish state at inception, and some Arab leaders talked about driving the Jews into the sea. According to Benny Morris, Jews felt that the invading Arab
armies aimed to slaughter the Jews. The Arab league stated that the invasion was to restore law and order and to prevent further bloodshed.
</item 72>

<item 73>
Shiraz
Shiraz is the economic center of southern Iran. The second half of the 19th century witnessed certain economic developments that greatly changed the economy of
Shiraz. The opening of the Suez Canal in 1869 allowed the extensive import into southern Iran of inexpensive European factory-made goods, either directly from
Europe or via India. Farmers in unprecedented numbers began planting cash crops such as opium poppy, tobacco, and cotton. Many of these export crops passed
through Shiraz on their way to the Persian Gulf. Iranian long-distance merchants from Fars developed marketing networks for these commodities, establishing
trading houses in Bombay, Calcutta, Port Said, Istanbul and even Hong Kong.Shiraz's economic base is in its provincial products, which include grapes, citrus
fruits, cotton and rice. Industries such as cement production, sugar, fertilizers, textile products, wood products, metalwork and rugs dominate. Shirāz also has
a major oil refinery and is also a major center for Iran's electronic industries. 53% of Iran's electronic investment has been centered in Shiraz.
</item 73>

<item 74>
Palermo
The city was founded in 734 BC by the Phoenicians as Ziz ('flower'). Palermo then became a possession of Carthage, before becoming part of the Roman Republic,
the Roman Empire and eventually part of the Byzantine Empire, for over a thousand years. The Greeks named the city Panormus meaning 'complete port'. From 831 to
1072 the city was under Arab rule during the Emirate of Sicily when the city first became a capital. The Arabs shifted the Greek name into Balarm, the root for
Palermo's present-day name. Following the Norman reconquest, Palermo became the capital of a new kingdom (from 1130 to 1816), the Kingdom of Sicily and the
capital of the Holy Roman Empire under Frederick II Holy Roman Emperor and Conrad IV of Germany, King of the Romans. Eventually Sicily would be united with the
Kingdom of Naples to form the Kingdom of the Two Sicilies until the Italian unification of 1860.
</item 74>

<item 75>
Shoalhaven Scheme
The Shoalhaven Scheme is a dual-purpose water supply and hydro-electric power generation scheme located on the South Coast region of New South Wales, Australia.
</item 75>

<item 76>
Upper and Lower Egypt
The two kingdoms of Upper and Lower Egypt were united c. 3000 BC, but each maintained its own regalia: the hedjet or White Crown for Upper Egypt and the deshret
or Red Crown for Lower Egypt. Thus, the pharaohs were known as the rulers of the Two Lands, and wore the pschent, a double crown, each half representing
sovereignty of one of the kingdoms. Ancient Egyptian tradition credited Menes, now believed to be the same as Narmer, as the king who united Upper and Lower
Egypt. On the Narmer Palette the king is depicted wearing the Red Crown in one scene and the White crown in another, and thereby showing his rule over both
Lands.
</item 76>

<item 77>
British Empire
The British Mandate of Palestine, where an Arab majority lived alongside a Jewish minority, presented the British with a similar problem to that of India. The
matter was complicated by large numbers of Jewish refugees seeking to be admitted to Palestine following the Holocaust, while Arabs were opposed to the creation
of a Jewish state. Frustrated by the intractability of the problem, attacks by Jewish paramilitary organisations and the increasing cost of maintaining its
military presence, Britain announced in 1947 that it would withdraw in 1948 and leave the matter to the United Nations to solve. The UN General Assembly
subsequently voted for a plan to partition Palestine into a Jewish and an Arab state.
</item 77>

<item 78>
Hevel Eilot Regional Council
Hevel Eilot Regional Council (, "Mo'atza Azorit Hevel Eilot") is a regional council in the Southern District of Israel, near the city of Eilat. It is the
southernmost regional council in Israel.
</item 78>

<item 79>
Karakum Desert
The desert is crossed by the second largest irrigation canal in the world, the Karakum Canal, which brings water from the Amu Darya to southern regions of the
desert. Construction on the canal was started in 1954 and completed in 1958. It is 1,375 km in length, and carries 13-20 km³ of water annually. Leakages from
the canal have created lakes and ponds along the canal and the rise in groundwater has caused widespread soil salination.
</item 79>

<item 80>
Umayyad Caliphate
From the caliphate's north-western African bases, a series of raids on coastal areas of the Visigothic Kingdom paved the way to the permanent occupation of most
of Iberia by the Umayyads (starting in 711), and on into south-eastern Gaul (last stronghold at Narbonne in 759). Hisham's reign witnessed the end of expansion
in the west, following the defeat of the Arab army by the Franks at the Battle of Tours in 732. In 739 a major Berber Revolt broke out in North Africa, which
was subdued only with difficulty, but it was followed by the collapse of Umayyad authority in al-Andalus. In India the Arab armies were defeated by the south
Indian Chalukya dynasty and by the north Indian Pratiharas Dynasty in the 8th century and the Arabs were driven out of India. In the Caucasus, the confrontation
with the Khazars peaked under Hisham: the Arabs established Derbent as a major military base and launched several invasions of the northern Caucasus, but failed
to subdue the nomadic Khazars.
</item 80>

<item 81>
Israel
After World War II, Britain found itself in intense conflict with the Jewish community over Jewish immigration limits, as well as continued conflict with the
Arab community over limit levels. The Haganah joined Irgun and Lehi in an armed struggle against British rule. At the same time, hundreds of thousands of Jewish
Holocaust survivors and refugees sought a new life far from their destroyed communities in Europe. The Yishuv attempted to bring these refugees to Palestine but
many were turned away or rounded up and placed in detention camps in Atlit and Cyprus by the British. Escalating violence culminated with the 1946 King David
Hotel bombing which Bruce Hoffman characterized as one of the "most lethal terrorist incidents of the twentieth century". In 1947, the British government
announced it would withdraw from Mandatory Palestine, stating it was unable to arrive at a solution acceptable to both Arabs and Jews.
</item 81>

<item 82>
Normans
Norman cultural and military influence spread from these new European centres to the Crusader states of the Near East, where their prince Bohemond I founded the
Principality of Antioch in the Levant, to Scotland and Wales in Great Britain, to Ireland, and to the coasts of north Africa and the Canary Islands.
</item 82>

<item 83>
Siege of Germanicia
The Siege of Germanicia or Marash was led by Muslim forces of the Rashidun Caliphate during their campaigns in Anatolia in 638. The city surrendered without
much bloodshed. This expedition is important because it marks the end of the military career of the legendary Arab Muslim general Khalid ibn Walid, who was
dismissed from the army a few months after his return from the expedition.
</item 83>

<item 84>
Gamal Abdel Nasser
By the end of 1957, Nasser nationalized all remaining British and French assets in Egypt, including the tobacco, cement, pharmaceutical, and phosphate
industries. When efforts to offer tax incentives and attract outside investments yielded no tangible results, he nationalized more companies and made them a
part of his economic development organization. He stopped short of total government control: two-thirds of the economy was still in private hands. This effort
achieved a measure of success, with increased agricultural production and investment in industrialization. Nasser initiated the Helwan steelworks, which
subsequently became Egypt's largest enterprise, providing the country with product and tens of thousands of jobs. Nasser also decided to cooperate with the
Soviet Union in the construction of the Aswan Dam to replace the withdrawal of US funds.
</item 84>

<item 85>
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 85>

<item 86>
Ur
Ur (Sumerian: Urim; Sumerian Cuneiform: 𒋀𒀕𒆠 URIM or 𒋀𒀊𒆠 URIM; Akkadian: Uru; Arabic: أور ‎ ‎) was an important Sumerian city - state in ancient Mesopotamia,
located at the site of modern Tell el - Muqayyar (Arabic: تل المقير ‎ ‎) in south Iraq's Dhi Qar Governorate. Although Ur was once a coastal city near the mouth
of the Euphrates on the Persian Gulf, the coastline has shifted and the city is now well inland, on the south bank of the Euphrates, 16 kilometres (9.9 mi) from
Nasiriyah in modern - day Iraq.
</item 86>

<item 87>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 87>

<item 88>
Kharg Island
Kharg Island () is a continental island in the Persian Gulf belonging to Iran. The island is located off the coast of Iran and northwest of the Strait of
Hormuz. Administered by the adjacent coastal Bushehr Province, Kharg Island provides a sea port for the export of oil and extends Iranian territorial sea claims
into the Persian Gulf oil fields. Located on Kharg Island is Kharg, the only city in the Kharg District.
</item 88>

<item 89>
Africa
In the late 19th century, the European imperial powers engaged in a major territorial scramble and occupied most of the continent, creating many colonial
territories, and leaving only two fully independent states: Ethiopia (known to Europeans as ``Abyssinia ''), and Liberia. Egypt and Sudan were never formally
incorporated into any European colonial empire; however, after the British occupation of 1882, Egypt was effectively under British administration until 1922.
</item 89>

<item 90>
History of Saudi Arabia
For much of the region's history a patchwork of tribal rulers controlled most of the area. The Al Saud (the Saudi royal family) emerged as minor tribal rulers
in Najd in central Arabia. From the mid-18th century, imbued with the religious zeal of the Wahhabi Islamic movement, they became aggressively expansionist.
Over the following 150 years, the extent of the Al Saud territory fluctuated. However, between 1902 and 1927, the Al Saud leader, Abdulaziz, carried out a
series of wars of conquest which resulted in his establishing the Kingdom of Saudi Arabia in 1930.
</item 90>

<item 91>
Port Said Governorate
Port Said Governorate ( "") is one of the Canal Zone governorates of Egypt. It is located in the northeastern part of the country, on the Mediterranean Sea at
the northern gate of the Suez Canal, making it the second most important harbor in Egypt. Its capital is the city of Port Said, and is the home of the Suez
Canal Authority historical administrative building and the Lighthouse of Port Said.
</item 91>

<item 92>
Rajasthan
This region receives less than 400 mm of rain in an average year. Temperatures can exceed 48 °C in the summer months and drop below freezing in the winter. The
Godwar, Marwar, and Shekhawati regions lie in the thorn scrub forest zone, along with the city of Jodhpur. The Luni River and its tributaries are the major
river system of Godwar and Marwar regions, draining the western slopes of the Aravallis and emptying southwest into the great Rann of Kutch wetland in
neighboring Gujarat. This river is saline in the lower reaches and remains potable only up to Balotara in Barmer district. The Ghaggar River, which originates
in Haryana, is an intermittent stream that disappears into the sands of the Thar Desert in the northern corner of the state and is seen as a remnant of the
primitive Saraswati river.
</item 92>

<item 93>
Thuringia
During the Middle Ages, Thuringia was situated at the border between Germanic and Slavic territories, marked by the Saale river. The Ostsiedlung movement led to
the assimilation of Slavic people between the 11th and the 13th century under German rule. The population growth increased during the 18th century and stayed
high until World War I, before it slowed within the 20th century and changed to a decline since 1990. Since the beginning of Urbanisation around 1840, the
Thuringian cities have higher growth rates resp. smaller rates of decline than rural areas (many villages lost half of their population since 1950, whereas the
biggest cities (Erfurt and Jena) keep growing).
</item 93>

<item 94>
Israel
Temperatures in Israel vary widely, especially during the winter. Coastal areas, such as those of Tel Aviv and Haifa, have a typical Mediterranean climate with
cool, rainy winters and long, hot summers. The area of Beersheba and the Northern Negev has a semi-arid climate with hot summers, cool winters and fewer rainy
days than the Mediterranean climate. The Southern Negev and the Arava areas have desert climate with very hot and dry summers, and mild winters with few days of
rain. The highest temperature in the continent of Asia (54.0 °C or 129.2 °F) was recorded in 1942 at Tirat Zvi kibbutz in the northern Jordan river valley.
</item 94>

<item 95>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 95>

<item 96>
Greeks
The Denyen seem to have been inhabitants of the city Adana in Cilicia. Pottery similar to that of Mycenae itself has been found in Tarsus of Cilicia and it
seems that some refugees from the Aegean went there after the collapse of the Mycenean civilization. These Cilicians seem to have been called Dananiyim, the
same word as Danaoi who attacked Egypt in 1191 BC along with the Quaouash (or Weshesh) who may be Achaeans. They were also called Danuna according to a Hittite
inscription and the same name is mentioned in the Amarna letters. Julius Pokorny reconstructs the name from the PIE root da:-: "flow, river", da:-nu: "any
moving liquid, drops", da: navo "people living by the river, Skyth. nomadic people (in Rigveda water-demons, fem.Da:nu primordial goddess), in Greek Danaoi,
Egypt. Danuna". It is also possible that the name Danaans is pre-Greek.
</item 96>

<item 97>
Near East
Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the
discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
</item 97>

<item 98>
1948 Arab–Israeli War
On 15 May 1948, the ongoing civil war transformed into an inter-state conflict between Israel and the Arab states, following the Israeli Declaration of
Independence the previous day. A combined invasion by Egypt, Jordan and Syria, together with expeditionary forces from Iraq, entered Palestine -- Jordan having
declared privately to Yishuv emissaries on 2 May that it would abide by a decision not to attack the Jewish state. The invading forces took control of the Arab
areas and immediately attacked Israeli forces and several Jewish settlements. The 10 months of fighting, interrupted by several truce periods, took place mostly
on the former territory of the British Mandate and for a short time also in the Sinai Peninsula and southern Lebanon.
</item 98>

<item 99>
Ancient Egyptian agriculture
The civilization of Ancient Egypt was indebted to the Nile River and its dependable seasonal flooding. The river's predictability and the fertile soil allowed
the Egyptians to build an empire on the basis of great agricultural wealth. Egyptians are credited as being one of the first groups of people to practice
agriculture on a large scale. This was possible because of the ingenuity of the Egyptians as they developed basin irrigation. Their farming practices allowed
them to grow staple food crops, especially grains such as wheat and barley, and industrial crops, such as flax and papyrus.
</item 99>

<item 100>
Red Sea
The Red Sea (also the Erythraean Sea) is a seawater inlet of the Indian Ocean, lying between Africa and Asia. The connection to the ocean is in the south
through the Bab el Mandeb strait and the Gulf of Aden. To the north lie the Sinai Peninsula, the Gulf of Aqaba, and the Gulf of Suez (leading to the Suez
Canal). The Red Sea is a Global 200 ecoregion. The sea is underlain by the Red Sea Rift which is part of the Great Rift Valley.
</item 100>
=== END ITEM id=c3daf184d68b73f9 ===
