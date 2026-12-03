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

=== ITEM id=10c8e190f2db5825 ===
Gold sentences and facts:
Sentence 0: Most historians[who?] consider Caliph Muawiyah (661–80) to have been the second ruler of the Umayyad dynasty, even though he was the first to assert the Umayyads' right to rule on a dynastic principle. It was really the caliphate of Uthman Ibn Affan (644–656), a member of Umayyad clan himself, that witnessed the revival and then the ascendancy of the Umayyad clan to the corridors of power. Uthman placed some of the trusted members of his clan at prominent and strong positions throughout the state. Most notable was the appointment of Marwan ibn al-Hakam, Uthman's first cousin, as his top advisor, which created a stir among the Hashimite companions of Muhammad, as Marwan along with his father Al-Hakam ibn Abi al-'As had been permanently exiled from Medina by Muhammad during his lifetime. Uthman also appointed as governor of Kufa his half-brother, Walid ibn Uqba, who was accused by Hashmites of leading prayer while under the influence of alcohol. Uthman also consolidated Muawiyah's governorship of Syria by granting him control over a larger area and appointed his foster brother Abdullah ibn Saad as the Governor of Egypt. However, since Uthman never named an heir, he cannot be considered the founder of a dynasty.
  Fact 0.0: Most historians consider Caliph Muawiyah (661–80) to have been the second ruler of the Umayyad dynasty.
  Fact 0.1: Caliph Muawiyah was the first to assert the Umayyads' right to rule on a dynastic principle.
  Fact 0.2: The caliphate of Uthman Ibn Affan (644–656) witnessed the revival of the Umayyad clan.
  Fact 0.3: The caliphate of Uthman Ibn Affan (644–656) witnessed the ascendancy of the Umayyad clan to the corridors of power.
  Fact 0.4: Uthman Ibn Affan was a member of the Umayyad clan.
  Fact 0.5: Uthman placed some trusted members of his clan at prominent and strong positions throughout the state.
  Fact 0.6: Uthman appointed Marwan ibn al-Hakam, Uthman's first cousin, as his top advisor.
  Fact 0.7: The appointment of Marwan ibn al-Hakam created a stir among the Hashimite companions of Muhammad.
  Fact 0.8: Marwan ibn al-Hakam and his father Al-Hakam ibn Abi al-'As had been permanently exiled from Medina by Muhammad during his lifetime.
  Fact 0.9: Uthman appointed his half-brother Walid ibn Uqba as governor of Kufa.
  Fact 0.10: Hashmites accused Walid ibn Uqba of leading prayer while under the influence of alcohol.
  Fact 0.11: Uthman consolidated Muawiyah's governorship of Syria by granting him control over a larger area.
  Fact 0.12: Uthman appointed his foster brother Abdullah ibn Saad as Governor of Egypt.
  Fact 0.13: Uthman never named an heir.
  Fact 0.14: Uthman cannot be considered the founder of a dynasty because he never named an heir.
Sentence 1: Mu'awiyah introduced postal service, Abd al-Malik extended it throughout his empire, and Walid made full use of it. The Umayyad Caliph Abd al-Malik developed a regular postal service. Umar bin Abdul-Aziz developed it further by building caravanserais at stages along the Khurasan highway. Relays of horses were used for the conveyance of dispatches between the caliph and his agents and officials posted in the provinces. The main highways were divided into stages of 12 miles (19 km) each and each stage had horses, donkeys or camels ready to carry the post. Primarily the service met the needs of Government officials, but travellers and their important dispatches were also benefitted by the system. The postal carriages were also used for the swift transport of troops. They were able to carry fifty to a hundred men at a time. Under Governor Yusuf bin Umar, the postal department of Iraq cost 4,000,000 dirhams a year.
  Fact 1.0: Mu'awiyah introduced postal service.
  Fact 1.1: Abd al-Malik extended postal service throughout his empire.
  Fact 1.2: Walid made full use of the postal service.
  Fact 1.3: Abd al-Malik was an Umayyad Caliph who developed a regular postal service.
  Fact 1.4: Umar bin Abdul-Aziz developed the postal service further by building caravanserais at stages along the Khurasan highway.
  Fact 1.5: Relays of horses were used for the conveyance of dispatches between the caliph and his agents and officials posted in the provinces.
  Fact 1.6: The main highways were divided into stages of 12 miles (19 km) each.
  Fact 1.7: Each stage had horses, donkeys or camels ready to carry the post.
  Fact 1.8: The postal service primarily met the needs of Government officials.
  Fact 1.9: Travellers and their important dispatches were also benefitted by the postal system.
  Fact 1.10: The postal carriages were used for the swift transport of troops.
  Fact 1.11: The postal carriages were able to carry fifty to a hundred men at a time.
  Fact 1.12: Under Governor Yusuf bin Umar, the postal department of Iraq cost 4,000,000 dirhams a year.

Retrieved items:
<item 1>
An-Nasir Dawud
An-Nasir Dawud was the son of Al-Mu'azzam, the Ayyubid Sultan of Damascus from 1218 to 1227. On his father's death, An-Nasir succeeded, but soon faced
opposition from his uncle, Al-Kamil of Egypt, who made war on him, conquering Jerusalem and Nablus. An-Nasir appealed for help to his other uncle, Al-Ashraf,
ruler of Harran. Al-Ashraf, however, betrayed his nephew, coming to an agreement with Al-Kamil to divide An-Nasir's lands between them - Al-Ashraf would take
Damascus and the north, while Al-Kamil took control of Palestine.
</item 1>

<item 2>
Umayyad Caliphate
Uthman also consolidated Muawiyah's governorship of Syria by granting him control over a larger area and appointed his foster brother Abdullah ibn Saad as the
Governor of Egypt. However, since Uthman never named an heir, he cannot be considered the founder of a dynasty.
</item 2>

<item 3>
Battle of Uhud
The battle was fought on Saturday, 22 December 624 (7 Shawwal AH 3 in the Islamic calendar) at the valley located in front of Mount Uhud. It occurred between a
force from the Muslim community of Medina led by the Islamic prophet Muhammad, and a force led by Abu Sufyan ibn Harb from Mecca, the town from which many of
the Muslims had previously emigrated. The Battle of Uhud was the second military encounter between the Meccans and the Muslims, preceded by the Battle of Badr
in 624, where a small Muslim army had defeated a larger Meccan army.
</item 3>

<item 4>
Yaruba dynasty
The Yaruba dynasty () (also spelled Ya'Aruba or Ya'arubi) were rulers of Oman between 1624 and 1742, holding the title of Imam. They expelled the Portuguese
from coastal strongholds in Muscat and united the country. They improved agriculture, expanded trade and built up Oman into a major maritime power. Their forces
expelled the Portuguese from East Africa north of Mozambique and established long-lasting settlements on Zanzibar, Mombasa and other parts of the coast. The
dynasty lost power during a succession struggle that started in 1712 and fell after a prolonged period of civil war.
</item 4>

<item 5>
Umayyad Caliphate
The conflict was arduous and bloody, and the Arab army even suffered a major defeat at the Battle of Marj Ardabil in 730. Marwan ibn Muhammad, the future Marwan
II, finally ended the war in 737 with a massive invasion that is reported to have reached as far as the Volga, but the Khazars remained unsubdued.
</item 5>

<item 6>
Siege of Jerusalem (636–637)
In 634, Abu Bakr died and was succeeded by Umar, who continued his own war of conquest. In May 636, Emperor Heraclius launched a major expedition to regain the
lost territory, but his army was defeated decisively at the Battle of Yarmouk in August 636. Thereafter, Abu Ubaidah, the Muslim commander - in - chief of the
Rashidun army in Syria, held a council of war in early October 636 to discuss future plans. Opinions of objectives varied between the coastal city of Caesarea
and Jerusalem. Abu Ubaidah could see the importance of both these cities, which had resisted all Muslim attempts at capture. Unable to decide on the matter, he
wrote to Caliph Umar for instructions. In his reply, the caliph ordered them to capture the latter. Accordingly, Abu Ubaidah marched towards Jerusalem from
Jabiya, with Khalid ibn Walid and his mobile guard leading the advance. The Muslims arrived at Jerusalem around early November, and the Byzantine garrison
withdrew into the fortified city.
</item 6>

<item 7>
Umayyad Caliphate
Conflicts over Uthman's policies led to his murder in 656. Ali, the cousin and son - in - law of Muhammad, became caliph and moved his capital from Medina to
Kufa. He soon met with resistance from several factions, especially from Muawiyah, the governor of Syria, who wanted Uthman's murderers arrested. Muhammad's
wife, Aisha, and two companions of Muhammad, Talhah and Al - Zubayr, supported this demand. The conflict resulted in the First Fitna (``civil war '') from 656
until 661. Ali was victorious against Aisha in the Battle of the Camel in 656 but the Battle of Siffin (July 657) against Muawiyah was inconclusive. Ali's
position als Caliph was weakened when he first agreed to an arbitration but then refused to accept the verdict, that both Ali and Muawiyah should step down and
a new Caliph be chosen. In 661, the most vociferous opponents of the arbitration, the Kharijites, tried to kill both rivals; while Ali was killed, the attempt
on Muawiyah failed.
</item 7>

<item 8>
Le calife de Bagdad
Le calife de Bagdad ("The Caliph of Baghdad") is an "opéra comique" in one act by the French composer François-Adrien Boieldieu with a libretto by Claude Godard
d'Aucourt de Saint-Just. It was first performed at the Opéra-Comique, Paris on 16 September 1800 and soon became highly popular throughout Europe. It was
Boieldieu's first major triumph. One member of the audience who was less impressed was the noted composer Luigi Cherubini who reproached Boieldieu, "Aren't you
ashamed of such a great success, and doing so little to deserve it?" Boieldieu immediately applied to Cherubini for lessons in compositional techniques.
</item 8>

<item 9>
Abul-Abbas
Abul-Abbas was an Asian elephant given to Carolingian emperor Charlemagne by the Abbasid caliph Harun al-Rashid. The elephant's name and events from his life
are recorded in the Carolingian "Annales regni Francorum," and he is mentioned in Einhard's "Vita Karoli Magni". However, no references to the gift or to
interactions with Charlemagne have been found in Abbasid records.
</item 9>

<item 10>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 10>

<item 11>
Umayyad Caliphate
The heavy engines, siege machines and baggage were carried on camels behind the army.
</item 11>

<item 12>
Siege of Germanicia
The Siege of Germanicia or Marash was led by Muslim forces of the Rashidun Caliphate during their campaigns in Anatolia in 638. The city surrendered without
much bloodshed. This expedition is important because it marks the end of the military career of the legendary Arab Muslim general Khalid ibn Walid, who was
dismissed from the army a few months after his return from the expedition.
</item 12>

<item 13>
Black Death
The Black Death ravaged much of the Islamic world. Plague was present in at least one location in the Islamic world virtually every year between 1500 and 1850.
Plague repeatedly struck the cities of North Africa. Algiers lost 30 to 50 thousand inhabitants to it in 1620–21, and again in 1654–57, 1665, 1691, and 1740–42.
Plague remained a major event in Ottoman society until the second quarter of the 19th century. Between 1701 and 1750, thirty-seven larger and smaller epidemics
were recorded in Constantinople, and an additional thirty-one between 1751 and 1800. Baghdad has suffered severely from visitations of the plague, and sometimes
two-thirds of its population has been wiped out.
</item 13>

<item 14>
Tawfik Abu Al-Huda
Tawfik Abu al-Huda () (also known as Tawfik Pasha Abul-Huda) (1894 – 1 July 1956) served several terms as Prime Minister of Jordan. First he served as Prime
minister of Transjordan from September 28, 1938 to October 15, 1944, and he served another term from December 28, 1947 to April 12, 1950. Between July 25, 1951
and May 5, 1953 and from May 4, 1954 to May 30, 1955 he served as Prime Minister of Jordan. During his last term as Prime Minister, he tried to consolidate the
power of King Hussein by holding parliamentary elections which many accused of being fraudulent.
</item 14>

<item 15>
Avicenna
Avicenna was born c. 980 in Afšana, a village near Bukhara (in present-day Uzbekistan), the capital of the Samanids, a Persian dynasty in Central Asia and
Greater Khorasan. His mother, named Setareh, was from Bukhara; his father, Abdullah, was a respected Ismaili scholar from Balkh, an important town of the
Samanid Empire, in what is today Balkh Province, Afghanistan, although this is not universally agreed upon. His father worked in the government of Samanid in
the village Kharmasain, a Sunni regional power. After five years, his younger brother, Mahmoud, was born. Avicenna first began to learn the Quran and literature
in such a way that when he was ten years old he had essentially learned all of them.
</item 15>

<item 16>
Middle Ages
At the emperor's death, the Byzantines had control of most of Italy, North Africa, and a small foothold in southern Spain. Justinian's reconquests have been
criticised by historians for overextending his realm and setting the stage for the Muslim conquests, but many of the difficulties faced by Justinian's
successors were due not just to over-taxation to pay for his wars but to the essentially civilian nature of the empire, which made raising troops difficult.
</item 16>

<item 17>
Umayyad Caliphate
Ali was assassinated in 661 by a Kharijite partisan. Six months later in the same year, in the interest of peace, Hasan ibn Ali, highly regarded for his wisdom
and as a peacemaker, and the Second Imam for the Shias, and the grandson of Muhammad, made a peace treaty with Muawiyah I. In the Hasan-Muawiya treaty, Hasan
ibn Ali handed over power to Muawiya on the condition that he be just to the people and keep them safe and secure, and after his death he not establish a
dynasty. This brought to an end the era of the Rightly Guided Caliphs for the Sunnis, and Hasan ibn Ali was also the last Imam for the Shias to be a Caliph.
Following this, Mu'awiyah broke the conditions of the agreement and began the Umayyad dynasty, with its capital in Damascus.
</item 17>

<item 18>
Middle Ages
The Islamic conquests reached their peak in the mid-8th century. The defeat of Muslim forces at the Battle of Poitiers in 732 led to the reconquest of southern
France by the Franks, but the main reason for the halt of Islamic growth in Europe was the overthrow of the Umayyad dynasty and its replacement by the Abbasid
dynasty. The Abbasids moved their capital to Baghdad and were more concerned with the Middle East than Europe, losing control of sections of the Muslim lands.
Umayyad descendants took over the Iberian Peninsula, the Aghlabids controlled North Africa, and the Tulunids became rulers of Egypt. By the middle of the 8th
century, new trading patterns were emerging in the Mediterranean; trade between the Franks and the Arabs replaced the old Roman patterns of trade. Franks traded
timber, furs, swords and slaves in return for silks and other fabrics, spices, and precious metals from the Arabs.
</item 18>

<item 19>
Portugal
After defeating the Visigoths in only a few months, the Umayyad Caliphate started expanding rapidly in the peninsula. Beginning in 711, the land that is now
Portugal became part of the vast Umayyad Caliphate's empire of Damascus, which stretched from the Indus river in the Indian sub-continent (now Pakistan) up to
the South of France, until its collapse in 750. That year the west of the empire gained its independence under Abd-ar-Rahman I with the establishment of the
Emirate of Córdoba. After almost two centuries, the Emirate became the Caliphate of Córdoba in 929, until its dissolution a century later in 1031 into no less
than 23 small kingdoms, called Taifa kingdoms.
</item 19>

<item 20>
Pope John III of Alexandria
During his papacy the Muslim ruler in Damascus was Marwan I as after the death of Yazid, the son of Mu'âwiyah and his son Muawiya II, Marwan I took control of
the East and of Egypt.
</item 20>

<item 21>
Middle Ages
Depopulation, deurbanisation, invasion, and movement of peoples, which had begun in Late Antiquity, continued in the Early Middle Ages. The barbarian invaders,
including various Germanic peoples, formed new kingdoms in what remained of the Western Roman Empire. In the 7th century, North Africa and the Middle East—once
part of the Eastern Roman Empire—came under the rule of the Caliphate, an Islamic empire, after conquest by Muhammad's successors. Although there were
substantial changes in society and political structures, the break with Antiquity was not complete. The still-sizeable Byzantine Empire survived in the east and
remained a major power. The empire's law code, the Code of Justinian, was rediscovered in Northern Italy in 1070 and became widely admired later in the Middle
Ages. In the West, most kingdoms incorporated the few extant Roman institutions. Monasteries were founded as campaigns to Christianise pagan Europe continued.
The Franks, under the Carolingian dynasty, briefly established the Carolingian Empire during the later 8th and early 9th century.
</item 21>

<item 22>
Battle of Badr
Battle of Badr Part of the Muslim - Quraish Wars Scene from Siyer - i Nebi, Hamza and Ali leading the Muslim armies at Badr. The writing is Ottoman Naskh. Date
13 March 624 CE / 17 Ramadan, 2 AH Location At the wells of Badr, 70 mi (110 km) southwest of Medina Result Decisive Muslim victory Belligerents Muslims of
Medina Quraish of Mecca Commanders and leaders Muhammad Hamza ibn Abd al - Muttalib Ali ibn Abi Talib Abu - Bakr Umar ibn Al - Khattab Abu Jahl ⱶ Utba ibn
Rabi'ah ⱶ Umayyah ibn Khalaf ⱶ Hind al - Hunnud Strength 313 infantry and cavalry: 2 horses and 70 camels 950 infantry and cavalry: 100 horses and 170 camels
Casualties and losses 14 killed 70 killed, 70 prisoners
</item 22>

<item 23>
Communications in Somalia
On 1 November 2013, international postal services for Somalia officially resumed. The Universal Postal Union is now assisting the Somali Postal Service to
develop its capacity, including providing technical assistance and basic mail processing equipment.
</item 23>

<item 24>
Mu'awiya ibn Hisham
Mu'awiya ibn Hisham () was an Arab general, the son of the Umayyad Caliph Hisham ibn Abd al-Malik (r. 723–743), who distinguished himself in the Arab–Byzantine
Wars. His son, Abd al-Rahman ibn Mu'awiya, was the founder of the Emirate of Córdoba and the Umayyad line of al-Andalus.
</item 24>

<item 25>
Communications in Somalia
The Somali Postal Service (Somali Post) is the national postal service of the Federal Government of Somalia. It is part of the Ministry of Information, Posts
and Telecommunication.
</item 25>

<item 26>
Mawdud
In 1113 Toghtekin of Damascus, tired of the ravages by the Christian forces against his territories, appealed to Mawdud to join him to invade the Kingdom of
Jerusalem. The two pillaged Galilee and besieged Tiberias, though without being able to capture it. On June 28, however, the Muslims defeated King Baldwin I of
Jerusalem's army at the Battle of Al-Sannabra. Reinforcements saved the Christian forces from total annihilation and prevented the Muslim commanders from
exploiting the victory, and ultimately forced them to retreat to Damascus due to a lack of supplies.
</item 26>

<item 27>
Postage stamps and postal history of India
Although the Indian Post Office was established in 1837, Asia's first adhesive stamp, the Scinde Dawk, was introduced in 1852 by Sir Bartle Frere, the British
East India Company's administrator of the province of Sind. The Indian postal system developed into an extensive, dependable and robust network providing
connectivity to almost all parts of India, Burma, the Straits Settlements and other areas controlled by the British East India Company (EIC). Based on the model
postal system introduced in England by the reformer, Rowland Hill, efficient postal services were provided at a low cost and enabled the smooth commercial,
military and administrative functioning of the EIC and its successor, the British Raj. The Imperial Posts co-existed with the several postal systems maintained
by various Indian states, some of which produced stamps for use within their respective dominions, while British Indian postage stamps were required for sending
mail beyond the boundaries of these states. Telegraphy and telephony made their appearance as part of the Posts before becoming separate departments. After the
Independence of India in 1947, the Indian postal service continues to function on a countrywide basis and provides many valuable, low cost services to the
public of India.
</item 27>

<item 28>
Umayyad Caliphate
Many Muslims criticized the Umayyads for having too many non-Muslim, former Roman administrators in their government. St John of Damascus was also a high
administrator in the Umayyad administration. As the Muslims took over cities, they left the peoples political representatives and the Roman tax collectors and
the administrators. The taxes to the central government were calculated and negotiated by the peoples political representatives. The Central government got paid
for the services it provided and the local government got the money for the services it provided. Many Christian cities also used some of the taxes on maintain
their churches and run their own organizations. Later the Umayyads were criticized by some Muslims for not reducing the taxes of the people who converted to
Islam. These new converts continues to pay the same taxes that were previously negotiated.
</item 28>

<item 29>
Mosaic
Some of the best examples of later Islamic mosaics were produced in Moorish Spain. The golden mosaics in the mihrab and the central dome of the Great Mosque in
Corduba have a decidedly Byzantine character. They were made between 965 and 970 by local craftsmen, supervised by a master mosaicist from Constantinople, who
was sent by the Byzantine Emperor to the Umayyad Caliph of Spain. The decoration is composed of colorful floral arabesques and wide bands of Arab calligraphy.
The mosaics were purported to evoke the glamour of the Great Mosque in Damascus, which was lost for the Umayyad family.
</item 29>

<item 30>
Said Ramadan
He was the son-in-law of Hassan al-Banna, the Muslim Brotherhood's founder, and emerged as one of the brotherhood's main leaders in the 1950s. Ramadan was often
accused by the Egyptian government of Gamal Abdul Nasser of being in the CIA's pay; after being expelled from Egypt for his activities, Ramadan moved to Saudi
Arabia where he was one of the original members of the constituent council of the Muslim World League, a charity and missionary group funded by the Saudi
government. From the 1950s, he was considered the Muslim Brotherhood's unofficial "foreign minister." He reestablished branches of the Muslim Brotherhood in
Jordan, Syria, Lebanon and Saudi Arabia between 1956 and 1958.
</item 30>

<item 31>
Abubakar Ibn Umar Garba
Abubakar Ibn Umar Garbai El-Kanemi of Borno (born 1957) is the Shehu, or traditional ruler, of the Borno Emirate in northeast Nigeria.
</item 31>

<item 32>
Umayyad Caliphate
Ali's son Hasan (the second Imam for the Shias), accepted Muawiyah as Caliph on the condition that he be just to the people and keep them safe and secure, and
that he not establish a dynasty to rule after his death. In spite of the latter condition, this marked the beginning of the Umayyad dynasty, with its capital in
Damascus.
</item 32>

<item 33>
Umayyad Caliphate
This put Ali in a weak position even amongst his own supporters. The most vociferous opponents in Ali's camp were the very same people who had forced Ali into
the ceasefire. They broke away from Ali's force, rallying under the slogan, "arbitration belongs to God alone." This group came to be known as the Kharijites
("those who leave"). In 659 Ali's forces and the Kharijites met in the Battle of Nahrawan. Although Ali won the battle, the constant conflict had begun to
affect his standing, and in the following years some Syrians seem to have acclaimed Muawiyah as a rival caliph.
</item 33>

<item 34>
Umayyad Caliphate
Following this battle, Ali fought a battle against Muawiyah, known as the Battle of Siffin. The battle was stopped before either side had achieved victory, and
the two parties agreed to arbitrate their dispute. After the battle Amr ibn al-As was appointed by Muawiyah as an arbitrator, and Ali appointed Abu Musa
Ashaari. Seven months later, in February 658, the two arbitrators met at Adhruh, about 10 miles north west of Maan in Jordon. Amr ibn al-As convinced Abu Musa
Ashaari that both Ali and Muawiyah should step down and a new Caliph be elected. Ali and his supporters were stunned by the decision which had lowered the
Caliph to the status of the rebellious Muawiyah I. Ali was therefore outwitted by Muawiyah and Amr. Ali refused to accept the verdict and found himself
technically in breach of his pledge to abide by the arbitration. This put Ali in a weak position even amongst his own supporters.
</item 34>

<item 35>
Somalis
The birth of Islam on the opposite side of Somalia's Red Sea coast meant that Somali merchants, sailors and expatriates living in the Arabian Peninsula
gradually came under the influence of the new religion through their converted Arab Muslim trading partners. With the migration of fleeing Muslim families from
the Islamic world to Somalia in the early centuries of Islam and the peaceful conversion of the Somali population by Somali Muslim scholars in the following
centuries, the ancient city-states eventually transformed into Islamic Mogadishu, Berbera, Zeila, Barawa and Merca, which were part of the Berberi civilization.
The city of Mogadishu came to be known as the City of Islam, and controlled the East African gold trade for several centuries.
</item 35>

<item 36>
Middle Ages
The ecclesiastical structure of the Roman Empire survived the movements and invasions in the west mostly intact, but the papacy was little regarded, and few of
the western bishops looked to the bishop of Rome for religious or political leadership. Many of the popes prior to 750 were more concerned with Byzantine
affairs and eastern theological controversies. The register, or archived copies of the letters, of Pope Gregory the Great (pope 590–604) survived, and of those
more than 850 letters, the vast majority were concerned with affairs in Italy or Constantinople. The only part of Western Europe where the papacy had influence
was Britain, where Gregory had sent the Gregorian mission in 597 to convert the Anglo-Saxons to Christianity. Irish missionaries were most active in Western
Europe between the 5th and the 7th centuries, going first to England and Scotland and then on to the continent. Under such monks as Columba (d. 597) and
Columbanus (d. 615), they founded monasteries, taught in Latin and Greek, and authored secular and religious works.
</item 36>

<item 37>
Umayyad Caliphate
The Umayyads have met with a largely negative reception from later Islamic historians, who have accused them of promoting a kingship (mulk, a term with
connotations of tyranny) instead of a true caliphate (khilafa). In this respect it is notable that the Umayyad caliphs referred to themselves not as khalifat
rasul Allah ("successor of the messenger of God", the title preferred by the tradition), but rather as khalifat Allah ("deputy of God"). The distinction seems
to indicate that the Umayyads "regarded themselves as God's representatives at the head of the community and saw no need to share their religious power with, or
delegate it to, the emergent class of religious scholars." In fact, it was precisely this class of scholars, based largely in Iraq, that was responsible for
collecting and recording the traditions that form the primary source material for the history of the Umayyad period. In reconstructing this history, therefore,
it is necessary to rely mainly on sources, such as the histories of Tabari and Baladhuri, that were written in the Abbasid court at Baghdad.
</item 37>

<item 38>
Punjab, Pakistan
The Punjabis followed a diverse plethora of faiths, mainly comprising Hinduism[citation needed] , when the Muslim Umayyad army led by Muhammad bin Qasim
conquered Sindh and Southern Punjab in 712, by defeating Raja Dahir. The Umayyad Caliphate was the second Islamic caliphate established after the death of
Muhammad. It was ruled by the Umayyad dynasty, whose name derives from Umayya ibn Abd Shams, the great-grandfather of the first Umayyad caliph. Although the
Umayyad family originally came from the city of Mecca, their capital was Damascus. Muhammad bin Qasim was the first to bring message of Islam to the population
of Punjab.[citation needed] Punjab was part of different Muslim Empires consisting of Afghans and Turkic peoples in co-operation with local Punjabi tribes and
others.[citation needed] In the 11th century, during the reign of Mahmud of Ghazni, the province became an important centre with Lahore as its second
capital[citation needed] of the Ghaznavid Empire based out of Afghanistan.
</item 38>

<item 39>
Ali
Ali was born inside the sacred sanctuary of the Kaaba in Mecca, the holiest place in Islam, to Abu Talib and Fatimah bint Asad. He was the first male who
accepted Islam, and, according to some authors, the first Muslim. Ali protected Muhammad from an early age and took part in almost all the battles fought by the
nascent Muslim community. After migrating to Medina, he married Muhammad's daughter Fatimah. He was appointed caliph by Muhammad's companions in 656, after
Caliph Uthman ibn Affan was assassinated. Ali's reign saw civil wars and in 661, he was attacked and assassinated by a Kharijite while praying in the Great
Mosque of Kufa, being martyred two days later.Ali is important to both Shias and Sunnis, politically and spiritually. The numerous biographical sources about
Ali are often biased according to sectarian lines, but they agree that he was a pious Muslim, devoted to the cause of Islam and a just ruler in accordance with
the Qur'an and the Sunnah.
</item 39>

<item 40>
Umayyad Caliphate
The Diwan of Umar, assigning annuities to all Arabs and to the Muslim soldiers of other races, underwent a change in the hands of the Umayyads. The Umayyads
meddled with the register and the recipients regarded pensions as the subsistence allowance even without being in active service. Hisham reformed it and paid
only to those who participated in battle. On the pattern of the Byzantine system the Umayyads reformed their army organization in general and divided it into
five corps: the centre, two wings, vanguards and rearguards, following the same formation while on march or on a battle field. Marwan II (740–50) abandoned the
old division and introduced Kurdus (cohort), a small compact body. The Umayyad troops were divided into three divisions: infantry, cavalry and artillery. Arab
troops were dressed and armed in Greek fashion. The Umayyad cavalry used plain and round saddles. The artillery used arradah (ballista), manjaniq (the mangonel)
and dabbabah or kabsh (the battering ram).
</item 40>

<item 41>
Umayyad Caliphate
Mu'awiyah introduced postal service, Abd al-Malik extended it throughout his empire, and Walid made full use of it. The Umayyad Caliph Abd al-Malik developed a
regular postal service. Umar bin Abdul-Aziz developed it further by building caravanserais at stages along the Khurasan highway. Relays of horses were used for
the conveyance of dispatches between the caliph and his agents and officials posted in the provinces. The main highways were divided into stages of 12 miles (19
km) each and each stage had horses, donkeys or camels ready to carry the post. Primarily the service met the needs of Government officials, but travellers and
their important dispatches were also benefitted by the system. The postal carriages were also used for the swift transport of troops. They were able to carry
fifty to a hundred men at a time. Under Governor Yusuf bin Umar, the postal department of Iraq cost 4,000,000 dirhams a year.
</item 41>

<item 42>
Umayyad Caliphate
Around 746, Abu Muslim assumed leadership of the Hashimiyya in Khurasan. In 747, he successfully initiated an open revolt against Umayyad rule, which was
carried out under the sign of the black flag. He soon established control of Khurasan, expelling its Umayyad governor, Nasr ibn Sayyar, and dispatched an army
westwards. Kufa fell to the Hashimiyya in 749, the last Umayyad stronghold in Iraq, Wasit, was placed under siege, and in November of the same year Abu al-Abbas
was recognized as the new caliph in the mosque at Kufa.[citation needed] At this point Marwan mobilized his troops from Harran and advanced toward Iraq. In
January 750 the two forces met in the Battle of the Zab, and the Umayyads were defeated. Damascus fell to the Abbasids in April, and in August, Marwan was
killed in Egypt.
</item 42>

<item 43>
Mosque of al-Zahir Baybars
The Mosque of al-Zahir Baybars is a mosque built in Cairo, Egypt by the Mamluk Sultan al-Zahir Baybars al-Bunduqdari (r. 1260-1277).
</item 43>

<item 44>
Battle of Balanjar (650s)
The Battle of Balanjar was a battle that took place during the First Khazar-Arab War between the armies of the Khazar Khaganate and the Caliphate, whose
commanding general was Abd ar-Rahman ibn Rabiah.
</item 44>

<item 45>
Ali
While Sunnis consider Ali the fourth and final of the Rashidun (rightly guided) caliphs, Shia Muslims regard Ali as the first Imam after Muhammad due to their
interpretation of the events at Ghadir Khumm. Shia Muslims also believe that Ali and the other Shia Imams (all of whom are from the Ahl al-Bayt, Muhammad's
household) are the rightful successors to Muhammad. Ali has also received recognition from a variety of non-Muslim organizations, such as the United Nations and
the World Organization for Human Rights, for his governance and social justice.
</item 45>

<item 46>
Valencia
The city remained in the hands of Christian troops until 1102, when the Almoravids retook the city and restored the Muslim religion. Although the self-styled
'Emperor of All Spain', Alfonso VI of León and Castile, drove them from the city, he was not strong enough to hold it. The Christians set it afire before
abandoning it, and the Almoravid Masdali took possession on 5 May 1109. The event was commemorated in a poem by Ibn Khafaja in which he thanked Yusuf ibn
Tashfin for the city's liberation.The declining power of the Almoravids coincided with the rise of a new dynasty in North Africa, the Almohads, who seized
control of the peninsula from the year 1145, although their entry into Valencia was deterred by Ibn Mardanis, King of Valencia and Murcia until 1171, at which
time the city finally fell to the North Africans. The two Muslim dynasties would rule Valencia for more than a century.
</item 46>

<item 47>
Umayyad Caliphate
Most historians[who?] consider Caliph Muawiyah (661–80) to have been the second ruler of the Umayyad dynasty, even though he was the first to assert the
Umayyads' right to rule on a dynastic principle. It was really the caliphate of Uthman Ibn Affan (644–656), a member of Umayyad clan himself, that witnessed the
revival and then the ascendancy of the Umayyad clan to the corridors of power. Uthman placed some of the trusted members of his clan at prominent and strong
positions throughout the state. Most notable was the appointment of Marwan ibn al-Hakam, Uthman's first cousin, as his top advisor, which created a stir among
the Hashimite companions of Muhammad, as Marwan along with his father Al-Hakam ibn Abi al-'As had been permanently exiled from Medina by Muhammad during his
lifetime. Uthman also appointed as governor of Kufa his half-brother, Walid ibn Uqba, who was accused by Hashmites of leading prayer while under the influence
of alcohol.
</item 47>

<item 48>
Umayyad Caliphate
From the caliphate's north-western African bases, a series of raids on coastal areas of the Visigothic Kingdom paved the way to the permanent occupation of most
of Iberia by the Umayyads (starting in 711), and on into south-eastern Gaul (last stronghold at Narbonne in 759). Hisham's reign witnessed the end of expansion
in the west, following the defeat of the Arab army by the Franks at the Battle of Tours in 732. In 739 a major Berber Revolt broke out in North Africa, which
was subdued only with difficulty, but it was followed by the collapse of Umayyad authority in al-Andalus. In India the Arab armies were defeated by the south
Indian Chalukya dynasty and by the north Indian Pratiharas Dynasty in the 8th century and the Arabs were driven out of India. In the Caucasus, the confrontation
with the Khazars peaked under Hisham: the Arabs established Derbent as a major military base and launched several invasions of the northern Caucasus, but failed
to subdue the nomadic Khazars.
</item 48>

<item 49>
Umayyad Caliphate
The Hashimiyya movement (a sub-sect of the Kaysanites Shia), led by the Abbasid family, overthrew the Umayyad caliphate. The Abbasids were members of the Hashim
clan, rivals of the Umayyads, but the word "Hashimiyya" seems to refer specifically to Abu Hashim, a grandson of Ali and son of Muhammad ibn al-Hanafiyya.
According to certain traditions, Abu Hashim died in 717 in Humeima in the house of Muhammad ibn Ali, the head of the Abbasid family, and before dying named
Muhammad ibn Ali as his successor. This tradition allowed the Abbasids to rally the supporters of the failed revolt of Mukhtar, who had represented themselves
as the supporters of Muhammad ibn al-Hanafiyya.
</item 49>

<item 50>
Muhammad's first revelation
Muhammad's first revelation was an event described in Islam as taking place in 610 AD, during which the Islamic prophet, Muhammad was visited by the archangel
Jibrīl, who revealed to him the beginnings of what would later become the Quran. The event took place in a cave called Hira, located on the mountain Jabal an -
Nour, near Mecca.
</item 50>
=== END ITEM id=10c8e190f2db5825 ===
