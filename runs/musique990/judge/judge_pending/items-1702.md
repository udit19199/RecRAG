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

This file has 5 items.

=== ITEM id=9e0d77042be73dd5 ===
Gold sentences and facts:
Sentence 0: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 0.0: The Toungoo dynasty regrouped.
  Fact 0.1: The Toungoo dynasty defeated the Portuguese in 1613.
  Fact 0.2: The Toungoo dynasty defeated Siam in 1614.
  Fact 0.3: The Toungoo dynasty restored a smaller, more manageable kingdom.
  Fact 0.4: The restored Toungoo kingdom encompassed Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 0.5: The Restored Toungoo kings created a legal and political framework.
  Fact 0.6: The basic features of the Restored Toungoo legal and political framework would continue well into the 19th century.
  Fact 0.7: The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 0.8: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 0.9: The Toungoo dynasty's trade and secular administrative reforms built a prosperous economy.
  Fact 0.10: The prosperous economy lasted for more than 80 years.
  Fact 0.11: From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 0.12: From the 1720s onward, the kingdom was beset with a nagging rebellion in Lan Na.
  Fact 0.13: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 0.14: Hanthawaddy forces sacked Ava in 1752.
  Fact 0.15: The sacking of Ava in 1752 ended the 266-year-old Toungoo Dynasty.
Sentence 1: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming an attitude of economic independence in regard to the Portuguese.
  Fact 1.0: The discovery of new maritime trade routes by Western European states allowed Western European states to avoid the Ottoman trade monopoly.
  Fact 1.1: The Portuguese discovery of the Cape of Good Hope occurred in 1488.
  Fact 1.2: The Portuguese discovery of the Cape of Good Hope initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean.
  Fact 1.3: The Ottoman-Portuguese naval wars in the Indian Ocean took place throughout the 16th century.
  Fact 1.4: The Somali Muslim Ajuran Empire was allied with the Ottomans.
  Fact 1.5: The Ajuran Empire defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage.
  Fact 1.6: The Ajuran Empire's new coinage followed the Ottoman pattern.
  Fact 1.7: The Ajuran Empire's new coinage proclaimed an attitude of economic independence in regard to the Portuguese.
Sentence 2: Mohinga (, ) is a rice noodle and fish soup from Myanmar and is an essential part of Burmese cuisine. It is considered by many to be the national dish of Myanmar. It is readily available in most parts of the country. In major cities, street hawkers and roadside stalls sell dozens of dishes of mohinga to the locals and passers-by. Usually eaten for breakfast, today the dish is being consumed more and more throughout the day.
  Fact 2.0: Mohinga is a rice noodle and fish soup from Myanmar.
  Fact 2.1: Mohinga is an essential part of Burmese cuisine.
  Fact 2.2: Mohinga is considered by many to be the national dish of Myanmar.
  Fact 2.3: Mohinga is readily available in most parts of Myanmar.
  Fact 2.4: In major cities, street hawkers and roadside stalls sell dozens of dishes of mohinga to locals and passers-by.
  Fact 2.5: Mohinga is usually eaten for breakfast.
  Fact 2.6: Today mohinga is being consumed more and more throughout the day.

Retrieved items:
<item 1>
Umayyad Caliphate
Many Muslims criticized the Umayyads for having too many non-Muslim, former Roman administrators in their government. St John of Damascus was also a high
administrator in the Umayyad administration. As the Muslims took over cities, they left the peoples political representatives and the Roman tax collectors and
the administrators. The taxes to the central government were calculated and negotiated by the peoples political representatives. The Central government got paid
for the services it provided and the local government got the money for the services it provided. Many Christian cities also used some of the taxes on maintain
their churches and run their own organizations. Later the Umayyads were criticized by some Muslims for not reducing the taxes of the people who converted to
Islam. These new converts continues to pay the same taxes that were previously negotiated.
</item 1>

<item 2>
Mohinga
Mohinga (, ) is a rice noodle and fish soup from Myanmar and is an essential part of Burmese cuisine. It is considered by many to be the national dish of
Myanmar. It is readily available in most parts of the country. In major cities, street hawkers and roadside stalls sell dozens of dishes of mohinga to the
locals and passers-by. Usually eaten for breakfast, today the dish is being consumed more and more throughout the day.
</item 2>

<item 3>
Mint (facility)
At about the same time, coins and mints appeared independently in China and spread to Korea and Japan. The manufacture of coins in the Roman Empire, dating from
about the 4th century BC, significantly influenced later development of coin minting in Europe.
</item 3>

<item 4>
Sheikh Mukhtar Mohamed Hussein
Sheikh Mukhtar Mohamed Hussein (, ‎; 1912 – June 12, 2012) was the speaker of the Somali parliament, and briefly an interim President of Somalia in 1969.
</item 4>

<item 5>
Marichjhanpi
Marichjhanpi is an island set in the mangrove forests of the Sundarbans in West Bengal, India. It is mostly remembered today for the incident in 1979 when the
newly elected Communist Party of India (Marxist) government of West Bengal forcibly evicted thousands of Bengali refugees who had settled on the island. The
government's actions resulted in the deaths of many refugees; although the exact number is unknown, researchers believe that at least several hundred people
died from police brutality, disease and starvation. The Marichjhanpi massacre forms the backdrop of Amitav Ghosh's novel, "The Hungry Tide."
</item 5>

<item 6>
Adhai Din Ka Jhonpra
The original building was partially destroyed and converted into a mosque by Qutb - ud - Din - Aibak of Delhi in the late 12th century. According to a local
legend, after defeating Vigraharaja's nephew Prithviraja III in the Second Battle of Tarain, Muhammad Ghori passed through Ajmer. There, he saw the magnificent
temples, and ordered his slave general Qutb - ud - Din - Aibak to destroy them, and construct a mosque -- all within 60 hours (that is, ​ 2 ⁄ days). The
artisans could not build a complete mosque in 60 hours time, but constructed a brick screen wall where Ghori could offer prayers. By the end of the century, a
complete mosque was built.
</item 6>

<item 7>
Somalis
A number of writing systems have been used over the years for transcribing the language. Of these, the Somali alphabet is the most widely used, and has been the
official writing script in Somalia since the government of former President of Somalia Mohamed Siad Barre formally introduced it in October 1972. The script was
developed by the Somali linguist Shire Jama Ahmed specifically for the Somali language, and uses all letters of the English Latin alphabet except p, v and z.
Besides Ahmed's Latin script, other orthographies that have been used for centuries for writing Somali include the long-established Arabic script and Wadaad's
writing. Indigenous writing systems developed in the twentieth century include the Osmanya, Borama and Kaddare scripts, which were invented by Osman Yusuf
Kenadid, Abdurahman Sheikh Nuur and Hussein Sheikh Ahmed Kaddare, respectively.
</item 7>

<item 8>
Somalis
Somalis (Somali: Soomaali, Arabic: صومال‎) are an ethnic group inhabiting the Horn of Africa (Somali Peninsula). The overwhelming majority of Somalis speak the
Somali language, which is part of the Cushitic branch of the Afro-Asiatic family. They are predominantly Sunni Muslim. Ethnic Somalis number around 16-20
million and are principally concentrated in Somalia (around 12.3 million), Ethiopia (4.6 million), Kenya (2.4 million), and Djibouti (464,600), with many also
residing in parts of the Middle East, North America and Europe.
</item 8>

<item 9>
Somalis
The Somali flag is an ethnic flag conceived to represent ethnic Somalis. It was created in 1954 by the Somali scholar Mohammed Awale Liban, after he had been
selected by the labour trade union of the Trust Territory of Somalia to come up with a design. Upon independence in 1960, the flag was adopted as the national
flag of the nascent Somali Republic. The five-pointed Star of Unity in the flag's center represents the Somali ethnic group inhabiting the five territories in
Greater Somalia.
</item 9>

<item 10>
Nawabs of Bengal and Murshidabad
The break - up of the centralised Mughal empire by 1750, led to the creation of numerous semi-independent kingdoms (all provinces of the former Mughal empire).
Nawab Siraj ud - Daulah was defeated by the British forces of Sir Robert Clive in the Battle of Plassey in 1757. Thereafter the Nawab of Bengal became a
``puppet ruler ''depending on military support from British East India company to secure their throne. Siraj - ud - Daulah was replaced by Mir Jaffer. He was
personally led to the throne by Robert Clive, after triumph of the British in the battle. He briefly tried to re-assert his power by allying with the Dutch, but
this plan was ended by the Battle of Chinsurah.
</item 10>

<item 11>
Yuan dynasty
When the Mongols placed the Uighurs of the Kingdom of Qocho over the Koreans at the court the Korean King objected, then the Mongol Emperor Kublai Khan rebuked
the Korean King, saying that the Uighur King of Qocho was ranked higher than the Karluk Kara-Khanid ruler, who in turn was ranked higher than the Korean King,
who was ranked last, because the Uighurs surrendered to the Mongols first, the Karluks surrendered after the Uighurs, and the Koreans surrendered last, and that
the Uighurs surrendered peacefully without violently resisting.
</item 11>

<item 12>
Communications in Somalia
The Somali Postal Service (Somali Post) is the national postal service of the Federal Government of Somalia. It is part of the Ministry of Information, Posts
and Telecommunication.
</item 12>

<item 13>
Communications in Somalia
There are a number of radio news agencies based in Somalia. Established during the colonial period, Radio Mogadishu initially broadcast news items in both
Somali and Italian. The station was modernized with Russian assistance following independence in 1960, and began offering home service in Somali, Amharic and
Oromo. After closing down operations in the early 1990s due to the civil war, the station was officially re-opened in the early 2000s by the Transitional
National Government. In the late 2000s, Radio Mogadishu also launched a complementary website of the same name, with news items in Somali, Arabic and English.
</item 13>

<item 14>
History of India
The Shunga Empire or Shunga Empire was an ancient Indian dynasty from Magadha that controlled vast areas of the Indian subcontinent from around 187 to 78 BCE.
The dynasty was established by Pushyamitra Shunga, after the fall of the Maurya Empire. Its capital was Pataliputra, but later emperors such as Bhagabhadra also
held court at Besnagar, modern Vidisha in Eastern Malwa. Pushyamitra Shunga ruled for 36 years and was succeeded by his son Agnimitra. There were ten Shunga
rulers. The empire is noted for its numerous wars with both foreign and indigenous powers. They fought battles with the Kalingas, Satavahanas, the Indo-Greeks,
and possibly the Panchalas and Mathuras. Art, education, philosophy, and other forms of learning flowered during this period including small terracotta images,
larger stone sculptures, and architectural monuments such as the Stupa at Bharhut, and the renowned Great Stupa at Sanchi. The Shunga rulers helped to establish
the tradition of royal sponsorship of learning and art.
</item 14>

<item 15>
Mu'awiya ibn Hisham
Mu'awiya ibn Hisham () was an Arab general, the son of the Umayyad Caliph Hisham ibn Abd al-Malik (r. 723–743), who distinguished himself in the Arab–Byzantine
Wars. His son, Abd al-Rahman ibn Mu'awiya, was the founder of the Emirate of Córdoba and the Umayyad line of al-Andalus.
</item 15>

<item 16>
Umayyad Caliphate
Following this battle, Ali fought a battle against Muawiyah, known as the Battle of Siffin. The battle was stopped before either side had achieved victory, and
the two parties agreed to arbitrate their dispute. After the battle Amr ibn al-As was appointed by Muawiyah as an arbitrator, and Ali appointed Abu Musa
Ashaari. Seven months later, in February 658, the two arbitrators met at Adhruh, about 10 miles north west of Maan in Jordon. Amr ibn al-As convinced Abu Musa
Ashaari that both Ali and Muawiyah should step down and a new Caliph be elected. Ali and his supporters were stunned by the decision which had lowered the
Caliph to the status of the rebellious Muawiyah I. Ali was therefore outwitted by Muawiyah and Amr. Ali refused to accept the verdict and found himself
technically in breach of his pledge to abide by the arbitration. This put Ali in a weak position even amongst his own supporters.
</item 16>

<item 17>
Djibouti
Djibouti ( (listen) jih-BOO-tee; Afar: Yibuuti, Arabic: جيبوتي‎ Jībūtī, French: Djibouti, Somali: Jabuuti, officially the Republic of Djibouti) is a country
located in the Horn of Africa. It is bordered by Eritrea in the north, Ethiopia in the west and south, and Somalia in the southeast. The remainder of the border
is formed by the Red Sea and the Gulf of Aden at the east. Djibouti occupies a total area of 23,200 km2 (8,958 sq mi). The state of Djibouti is predominantly
inhabited by two ethnic groups, the Somali and the Afar people, the Somalis being the major ethnic group of the country.
</item 17>

<item 18>
Somalis
Qur'anic schools (also known as dugsi) remain the basic system of traditional religious instruction in Somalia. They provide Islamic education for children,
thereby filling a clear religious and social role in the country. Known as the most stable local, non-formal system of education providing basic religious and
moral instruction, their strength rests on community support and their use of locally made and widely available teaching materials. The Qur'anic system, which
teaches the greatest number of students relative to other educational sub-sectors, is oftentimes the only system accessible to Somalis in nomadic as compared to
urban areas. A study from 1993 found, among other things, that "unlike in primary schools where gender disparity is enormous, around 40 per cent of Qur'anic
school pupils are girls; but the teaching staff have minimum or no qualification necessary to ensure intellectual development of children." To address these
concerns, the Somali government on its own part subsequently established the Ministry of Endowment and Islamic Affairs, under which Qur'anic education is now
regulated.
</item 18>

<item 19>
Mali
In the late 14th century, the Songhai gradually gained independence from the Mali Empire and expanded, ultimately subsuming the entire eastern portion of the
Mali Empire. The Songhai Empire's eventual collapse was largely the result of a Moroccan invasion in 1591, under the command of Judar Pasha. The fall of the
Songhai Empire marked the end of the region's role as a trading crossroads. Following the establishment of sea routes by the European powers, the trans-Saharan
trade routes lost significance.
</item 19>

<item 20>
Kanije Eyalet
The province of Kanije was established in 1600 after the town of Kanije was captured from Habsburgs. This newly conquered area was joined with territory of
Zigetvar Province, which was formed in 1596 from some sanjaks of Budin Province (which had been expanded as a result of the Ottoman territorial gains during the
Long War) and Bosnia Province. The Kanije Eyalet existed until the capture of Kanije by Habsburg Monarchy in 1690. It was formally ceded to Habsburg Monarchy by
the Treaty of Karlowitz in 1699.
</item 20>

<item 21>
Nawabs of Bengal and Murshidabad
After the defeat at Battle of Buxar and grant of the Diwani (revenue collection) of Bengal by the then Mughal Emperor Shah Alam II, to the British East India
Company in August 1765 and the appointment of Warren Hastings by the East India Company as their first Governor General of Bengal in 1773, the Nawabs authority
became restricted. By 1773, British East India company asserted much authority and formed the Bengal Presidency over areas ruled by the Nawabs i.e. the Bengal
subah, along with some other regions and abolished the system of Dual Government. In 1793 (during Nawab Mubarak ud - Daulah's reign), the Nizamat (military
power, civil and criminal justice) was abolished, British East India company thus annexed this former Mughal province as part of their empire and took complete
control of the region, and the Nawabs of Bengal became mere pensioners of the British East India Company. All the Diwan offices except the Diwan Ton were also
abolished.
</item 21>

<item 22>
Umayyad Caliphate
From the caliphate's north-western African bases, a series of raids on coastal areas of the Visigothic Kingdom paved the way to the permanent occupation of most
of Iberia by the Umayyads (starting in 711), and on into south-eastern Gaul (last stronghold at Narbonne in 759). Hisham's reign witnessed the end of expansion
in the west, following the defeat of the Arab army by the Franks at the Battle of Tours in 732. In 739 a major Berber Revolt broke out in North Africa, which
was subdued only with difficulty, but it was followed by the collapse of Umayyad authority in al-Andalus. In India the Arab armies were defeated by the south
Indian Chalukya dynasty and by the north Indian Pratiharas Dynasty in the 8th century and the Arabs were driven out of India. In the Caucasus, the confrontation
with the Khazars peaked under Hisham: the Arabs established Derbent as a major military base and launched several invasions of the northern Caucasus, but failed
to subdue the nomadic Khazars.
</item 22>

<item 23>
Somalis
Following World War II, Britain retained control of both British Somaliland and Italian Somaliland as protectorates. In 1945, during the Potsdam Conference, the
United Nations granted Italy trusteeship of Italian Somaliland, but only under close supervision and on the condition — first proposed by the Somali Youth
League (SYL) and other nascent Somali political organizations, such as Hizbia Digil Mirifle Somali (HDMS) and the Somali National League (SNL) — that Somalia
achieve independence within ten years. British Somaliland remained a protectorate of Britain until 1960.
</item 23>

<item 24>
History of the Ming dynasty
Despite greater efficiency, there were still factors which the government could not control that limited the transportation of taxed grain; for example, in 1420
a widespread crop failure and poor harvest dramatically reduced the tax grain delivered to the central government.
</item 24>

<item 25>
Somalis
The young directors Abdisalam Aato of Olol Films and Abdi Malik Isak are at the forefront of this quiet revolution.
</item 25>

<item 26>
Names of Myanmar
Ma Thanegi records that the first use of the name 'Mranma' for the country is to be found on a 3 feet (91 cm) high stone inscription dated 597 ME (Traditional
Burmese calendar) or 1235 CE. The stone is from the reign of Kyaswa, (1234 - 1250) son of King Htilominlo (Nadaungmya), Bagan. It is written in early Burmese
script. Although the middle of the front side of this stone is damaged, the first line of the better - protected reverse side clearly shows မြန်မာပြည် (``Mranma
kingdom ''). The inscription is known as the 'Yadana Kon Htan Inscription'. At present it is in Bagan recorded as stone number 43 in the Archaeological
Department's collection.
</item 26>

<item 27>
Somalis
A referendum was held in neighboring Djibouti (then known as French Somaliland) in 1958, on the eve of Somalia's independence in 1960, to decide whether or not
to join the Somali Republic or to remain with France. The referendum turned out in favour of a continued association with France, largely due to a combined yes
vote by the sizable Afar ethnic group and resident Europeans. There was also widespread vote rigging, with the French expelling thousands of Somalis before the
referendum reached the polls. The majority of those who voted no were Somalis who were strongly in favour of joining a united Somalia, as had been proposed by
Mahmoud Harbi, Vice President of the Government Council. Harbi was killed in a plane crash two years later. Djibouti finally gained its independence from France
in 1977, and Hassan Gouled Aptidon, a Somali who had campaigned for a yes vote in the referendum of 1958, eventually wound up as Djibouti's first president
(1977–1991).
</item 27>

<item 28>
Suka Makmue
Suka Makmue is a town in Aceh province of Indonesia and it is the seat (capital) of Nagan Raya Regency.
</item 28>

<item 29>
Somalis
Somali dialects are divided into three main groups: Northern, Benaadir and Maay. Northern Somali (or Northern-Central Somali) forms the basis for Standard
Somali. Benaadir (also known as Coastal Somali) is spoken on the Benadir coast from Adale to south of Merca, including Mogadishu, as well as in the immediate
hinterland. The coastal dialects have additional phonemes which do not exist in Standard Somali. Maay is principally spoken by the Digil and Mirifle (Rahanweyn)
clans in the southern areas of Somalia.
</item 29>

<item 30>
Somalis
The history of Islam in Somalia is as old as the religion itself. The early persecuted Muslims fled to various places in the region, including the city of Zeila
in modern-day northern Somalia, so as to seek protection from the Quraysh. Somalis were among the first populations on the continent to embrace Islam. With very
few exceptions, Somalis are entirely Muslims, the majority belonging to the Sunni branch of Islam and the Shafi`i school of Islamic jurisprudence, although a
few are also adherents of the Shia Muslim denomination.
</item 30>

<item 31>
Punjab, Pakistan
The Punjabis followed a diverse plethora of faiths, mainly comprising Hinduism[citation needed] , when the Muslim Umayyad army led by Muhammad bin Qasim
conquered Sindh and Southern Punjab in 712, by defeating Raja Dahir. The Umayyad Caliphate was the second Islamic caliphate established after the death of
Muhammad. It was ruled by the Umayyad dynasty, whose name derives from Umayya ibn Abd Shams, the great-grandfather of the first Umayyad caliph. Although the
Umayyad family originally came from the city of Mecca, their capital was Damascus. Muhammad bin Qasim was the first to bring message of Islam to the population
of Punjab.[citation needed] Punjab was part of different Muslim Empires consisting of Afghans and Turkic peoples in co-operation with local Punjabi tribes and
others.[citation needed] In the 11th century, during the reign of Mahmud of Ghazni, the province became an important centre with Lahore as its second
capital[citation needed] of the Ghaznavid Empire based out of Afghanistan.
</item 31>

<item 32>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 32>

<item 33>
Somalis
Growing out of the Somali people's rich storytelling tradition, the first few feature-length Somali films and cinematic festivals emerged in the early 1960s,
immediately after independence. Following the creation of the Somali Film Agency (SFA) regulatory body in 1975, the local film scene began to expand rapidly.
The Somali filmmaker Ali Said Hassan concurrently served as the SFA's representative in Rome. In the 1970s and early 1980s, popular musicals known as riwaayado
were the main driving force behind the Somali movie industry. Epic and period films as well as international co-productions followed suit, facilitated by the
proliferation of video technology and national television networks. Said Salah Ahmed during this period directed his first feature film, The Somali Darwish (The
Somalia Dervishes), devoted to the Dervish State. In the 1990s and 2000s, a new wave of more entertainment-oriented movies emerged. Referred to as Somaliwood,
this upstart, youth-based cinematic movement has energized the Somali film industry and in the process introduced innovative storylines, marketing strategies
and production techniques.
</item 33>

<item 34>
Somalis
In 1975, the most prominent government reforms regarding family law in a Muslim country were set in motion in the Somali Democratic Republic, which put women
and men, including husbands and wives, on complete equal footing. The 1975 Somali Family Law gave men and women equal division of property between the husband
and wife upon divorce and the exclusive right to control by each spouse over his or her personal property.
</item 34>

<item 35>
Sino-Tibetan relations during the Ming dynasty
According to Chen, the Ming officer of Hezhou (modern day Linxia) informed the Hongwu Emperor that the general situation in Dbus and Gtsang "was under control,"
and so he suggested to the emperor that he offer the second Phagmodru ruler, Jamyang Shakya Gyaltsen, an official title. According to the Records of the
Founding Emperor, the Hongwu Emperor issued an edict granting the title "Initiation State Master" to Sagya Gyaincain, while the latter sent envoys to the Ming
court to hand over his jade seal of authority along with tribute of colored silk and satin, statues of the Buddha, Buddhist scriptures, and sarira.
</item 35>

<item 36>
Jibrell Ali Salad
President Jibrell Ali Salaad was born 1939 in Laasqoray in Sanaag region of Somalia. His full name is Jibrell Ali Salaad Aadan Garaad Awl. He is a member of the
Warsangeli Royal family, one of the oldest royal dynasties in Somalia which dates back to the 13th century.
</item 36>

<item 37>
Yaruba dynasty
The Yaruba dynasty () (also spelled Ya'Aruba or Ya'arubi) were rulers of Oman between 1624 and 1742, holding the title of Imam. They expelled the Portuguese
from coastal strongholds in Muscat and united the country. They improved agriculture, expanded trade and built up Oman into a major maritime power. Their forces
expelled the Portuguese from East Africa north of Mozambique and established long-lasting settlements on Zanzibar, Mombasa and other parts of the coast. The
dynasty lost power during a succession struggle that started in 1712 and fell after a prolonged period of civil war.
</item 37>

<item 38>
Mali
Although Mali has enjoyed a reasonably good inter-ethnic relationships based on the long history of coexistence, some hereditary servitude and bondage
relationship exist, as well as ethnic tension between settled Songhai and nomadic Tuaregs of the north. Due to a backlash against the northern population after
independence, Mali is now in a situation where both groups complain about discrimination on the part of the other group. This conflict also plays a role in the
continuing Northern Mali conflict where there is a tension between both Tuaregs and the Malian government, and the Tuaregs and radical Islamists who are trying
to establish sharia law.
</item 38>

<item 39>
Banu Amela
They trace their genealogy back to Amela bin Saba'a bin Yashjeb bin Ya'arib bin Qahtan who left Yemen after the fourth destruction of the Marib Dam around 200
B.C. They dwelled in Jordan and Syria settling the southern highlands and eastern valley of modern Lebanon.
</item 39>

<item 40>
Somalis
The birth of Islam on the opposite side of Somalia's Red Sea coast meant that Somali merchants, sailors and expatriates living in the Arabian Peninsula
gradually came under the influence of the new religion through their converted Arab Muslim trading partners. With the migration of fleeing Muslim families from
the Islamic world to Somalia in the early centuries of Islam and the peaceful conversion of the Somali population by Somali Muslim scholars in the following
centuries, the ancient city-states eventually transformed into Islamic Mogadishu, Berbera, Zeila, Barawa and Merca, which were part of the Berberi civilization.
The city of Mogadishu came to be known as the City of Islam, and controlled the East African gold trade for several centuries.
</item 40>

<item 41>
History of South Sudan
The lack of formal authority was filled in the 1850s by a set of powerful merchant princes. In the east Muhammad Ahmad al-Aqqad controlled much land, but the
most powerful was Al-Zubayr Rahma Mansur who came to control the Bahr el Ghazal and other parts of South Sudan. Al-Zubayr was a merchant from Khartoum, who
hired his own private army and marched south.
</item 41>

<item 42>
Somalis
Somali people in the Horn of Africa are divided among different countries (Somalia, Djibouti, Ethiopia, and northeastern Kenya) that were artificially and some
might say arbitrarily partitioned by the former imperial powers. Pan-Somalism is an ideology that advocates the unification of all ethnic Somalis once part of
Somali empires such as the Ajuran Empire, the Adal Sultanate, the Gobroon Dynasty and the Dervish State under one flag and one nation. The Siad Barre regime
actively promoted Pan-Somalism, which eventually led to the Ogaden War between Somalia on one side, and Ethiopia, Cuba and the Soviet Union on the other.
</item 42>

<item 43>
Ogaden War
As Somalia gained military strength, Ethiopia grew weaker. In September 1974, Emperor Haile Selassie had been overthrown by the Derg (the military council),
marking a period of turmoil. The Derg quickly fell into internal conflict to determine who would have primacy. Meanwhile, various anti-Derg as well as
separatist movements began throughout the country. The regional balance of power now favoured Somalia.
</item 43>

<item 44>
Somalia at the 2008 Summer Olympics
Somalia sent a delegation to compete at the 2008 Summer Olympics in Beijing, China. The country's participation at Beijing marked its seventh in the Summer
Olympics since its debut in 1972 Games. The delegation included two track and field athletes: sprinter Samiya Yuusf Omar and long-distance runner Abdinasir Said
Ibrahim. Neither athlete progressed past the first round of their respective competitions. Omar's story, having trained in Mogadishu during the Somali Civil
War, was covered by the media at the time, and later featured in a graphic novel following her death.
</item 44>

<item 45>
Somali Latin alphabet
The Somali Latin alphabet is an official writing script in the Federal Republic of Somalia and its constituent Federal Member States. It was developed by the
Somali linguist Shire Jama Ahmed specifically for transcribing the Somali language, and is based on the Latin script. The Somali Latin alphabet uses all letters
of the English Latin alphabet except "p", "v" and "z". There are no diacritics or other special characters, although it includes three consonant digraphs: DH,
KH and SH. Tone is not marked and a word-initial glottal stop is also not shown. Capital letters are used for names and at the beginning of a sentence.
</item 45>

<item 46>
History of India
The empire went into decline thereafter. The Mughals suffered several blows due to invasions from Marathas and Afghans. During the decline of the Mughal Empire,
several smaller states rose to fill the power vacuum and themselves were contributing factors to the decline. In 1737, the Maratha general Bajirao of the
Maratha Empire invaded and plundered Delhi. Under the general Amir Khan Umrao Al Udat, the Mughal Emperor sent 8,000 troops to drive away the 5,000 Maratha
cavalry soldiers. Baji Rao, however, easily routed the novice Mughal general and the rest of the imperial Mughal army fled. In 1737, in the final defeat of
Mughal Empire, the commander-in-chief of the Mughal Army, Nizam-ul-mulk, was routed at Bhopal by the Maratha army. This essentially brought an end to the Mughal
Empire. In 1739, Nader Shah, emperor of Iran, defeated the Mughal army at the Battle of Karnal.
</item 46>

<item 47>
Umayyad Caliphate
The Hashimiyya movement (a sub-sect of the Kaysanites Shia), led by the Abbasid family, overthrew the Umayyad caliphate. The Abbasids were members of the Hashim
clan, rivals of the Umayyads, but the word "Hashimiyya" seems to refer specifically to Abu Hashim, a grandson of Ali and son of Muhammad ibn al-Hanafiyya.
According to certain traditions, Abu Hashim died in 717 in Humeima in the house of Muhammad ibn Ali, the head of the Abbasid family, and before dying named
Muhammad ibn Ali as his successor. This tradition allowed the Abbasids to rally the supporters of the failed revolt of Mukhtar, who had represented themselves
as the supporters of Muhammad ibn al-Hanafiyya.
</item 47>

<item 48>
Coinage of India
The Gupta Empire produced large numbers of gold coins depicting the Gupta kings performing various rituals, as well as silver coins clearly influenced by those
of the earlier Western Satraps by Chandragupta II.
</item 48>

<item 49>
Umayyad Caliphate
The Diwan of Umar, assigning annuities to all Arabs and to the Muslim soldiers of other races, underwent a change in the hands of the Umayyads. The Umayyads
meddled with the register and the recipients regarded pensions as the subsistence allowance even without being in active service. Hisham reformed it and paid
only to those who participated in battle. On the pattern of the Byzantine system the Umayyads reformed their army organization in general and divided it into
five corps: the centre, two wings, vanguards and rearguards, following the same formation while on march or on a battle field. Marwan II (740–50) abandoned the
old division and introduced Kurdus (cohort), a small compact body. The Umayyad troops were divided into three divisions: infantry, cavalry and artillery. Arab
troops were dressed and armed in Greek fashion. The Umayyad cavalry used plain and round saddles. The artillery used arradah (ballista), manjaniq (the mangonel)
and dabbabah or kabsh (the battering ram).
</item 49>

<item 50>
Communications in Somalia
On 1 November 2013, international postal services for Somalia officially resumed. The Universal Postal Union is now assisting the Somali Postal Service to
develop its capacity, including providing technical assistance and basic mail processing equipment.
</item 50>
=== END ITEM id=9e0d77042be73dd5 ===

=== ITEM id=90d29a0527d2381e ===
Gold sentences and facts:
Sentence 0: The Umchabezi River is a tributary of the Mzingwane River in Beitbridge District and Gwanda District, Zimbabwe. The main dam on the river is Makado Dam, which supplies water for commercial irrigation.
  Fact 0.0: The Umchabezi River is a tributary of the Mzingwane River.
  Fact 0.1: The Umchabezi River is in Beitbridge District, Zimbabwe.
  Fact 0.2: The Umchabezi River is in Gwanda District, Zimbabwe.
  Fact 0.3: The main dam on the Umchabezi River is Makado Dam.
  Fact 0.4: Makado Dam supplies water for commercial irrigation.
Sentence 1: The Mzingwane River, formerly known Umzingwane River as or Umzingwani River is a major left-bank tributary of the Limpopo River in Zimbabwe. It rises near Fort Usher, Matobo District, south of Bulawayo and flows into the Limpopo River near Beitbridge, downstream of the mouth of the Shashe River and upstream of the mouth of the Bubye River.
  Fact 1.0: The Mzingwane River was formerly known as the Umzingwane River.
  Fact 1.1: The Mzingwane River was formerly known as the Umzingwani River.
  Fact 1.2: The Mzingwane River is a major left-bank tributary of the Limpopo River in Zimbabwe.
  Fact 1.3: The Mzingwane River rises near Fort Usher, Matobo District, south of Bulawayo.
  Fact 1.4: The Mzingwane River flows into the Limpopo River near Beitbridge.
  Fact 1.5: The Mzingwane River's mouth into the Limpopo is downstream of the mouth of the Shashe River.
  Fact 1.6: The Mzingwane River's mouth into the Limpopo is upstream of the mouth of the Bubye River.

Retrieved items:
<item 1>
Metsimotlhabe River
The Metsimotlhabe River is the largest river in the Kweneng District of Botswana, draining the area that lies to the south of Molepolole into the Notwane River,
in turn a tributary of the Limpopo River.
</item 1>

<item 2>
Visherka River
Visherka River () is a river in Perm Krai, Russia, a right tributary of the Kolva River. It is long, and its drainage basin covers . It flows out of lake
Chusovskoe in the north of the Cherdynsky District near its border with the Komi Republic. Its mouth is upstream of the uninhabited village of Bogatyryovo, from
the mouth of the Kolva River. Its most significant tributaries are:
</item 2>

<item 3>
Congo River
The sources of the Congo are in the highlands and mountains of the East African Rift, as well as Lake Tanganyika and Lake Mweru, which feed the Lualaba River,
which then becomes the Congo below Boyoma Falls. The Chambeshi River in Zambia is generally taken as the source of the Congo in line with the accepted practice
worldwide of using the longest tributary, as with the Nile River.
</item 3>

<item 4>
Mzingwane River
The Mzingwane River, formerly known Umzingwane River as or Umzingwani River is a major left-bank tributary of the Limpopo River in Zimbabwe. It rises near Fort
Usher, Matobo District, south of Bulawayo and flows into the Limpopo River near Beitbridge, downstream of the mouth of the Shashe River and upstream of the
mouth of the Bubye River.
</item 4>

<item 5>
Klehini River
The Klehini River is about long from its source in British Columbia to its mouth at the Chilkat River, of which it is the largest tributary. The Klehini River
is renowned for its salmon runs, its biannual congregation of bald eagles—the second largest in the Haines area after the Chilkat River's Council Grounds—and
for the Klehini Falls. The Klehini also delineates the northern boundary of the Chilkat Range.
</item 5>

<item 6>
Umchabezi River
The Umchabezi River is a tributary of the Mzingwane River in Beitbridge District and Gwanda District, Zimbabwe. The main dam on the river is Makado Dam, which
supplies water for commercial irrigation.
</item 6>

<item 7>
Orange River
Orange Gariep, Oranje, Senqu River Sunset over the Orange River near Upington in the Northern Cape Countries Lesotho, South Africa, Namibia Tributaries - right
Caledon River, Vaal River, Fish River (Namibia) Landmarks Gariep Dam, Augrabies Falls Source Thaba Putsoa - location Maloti Mountains (Drakensberg), Lesotho -
elevation 3,350 m (10,991 ft) Mouth Alexander Bay - location Atlantic Ocean Length 2,200 km (1,367 mi) Basin 973,000 km (375,677 sq mi) Discharge - average 365
m / s (12,890 cu ft / s) The course and watershed of the Orange River, Caledon River and Vaal River. This map shows a conservative border for the watershed.
Specifically, the Kalahari basin is excluded, as some sources say it is endorheic. Some other sources using computational methods show a basin which includes
parts of Botswana (and hence of the Kalahari).
</item 7>

<item 8>
Marira
Marira is a village in the rural areas of Shurugwi, Midlands Province, Zimbabwe, 25 km southeast of Shurugwi along the main road to Masvingo, Beit Bridge from
Gweru thereby linking it with main cities of Zimbabwe and other neighbouring countries in the region notably South Africa and Botswana. Of all the rural areas
in Shurugwi, this has been strategically located. The first people to stay here were settled by the white settlers from the British South Africa Company who
were coming from South Africa commonly known in the local language as "Majoni" after they were forcibly removed from their lands during the 19th century.
"Mujoni" was someone from Johannesburg which locally is shortened 'Joni' just like 'muzulu' for a Zulu speaking person, " for someone from Zambia etc. "Majoni"
when they are many.
</item 8>

<item 9>
Ekulu River
The River Ekulu is a long river and the largest body of water in the city of Enugu in Enugu State, southeastern Nigeria, and it originates in the same city as
well.
</item 9>

<item 10>
Nile
The source of the Nile is sometimes considered to be Lake Victoria, but the lake has feeder rivers of considerable size. The Kagera River, which flows into Lake
Victoria near the Tanzanian town of Bukoba, is the longest feeder, although sources do not agree on which is the longest tributary of the Kagera and hence the
most distant source of the Nile itself. It is either the Ruvyironza, which emerges in Bururi Province, Burundi, or the Nyabarongo, which flows from Nyungwe
Forest in Rwanda. The two feeder rivers meet near Rusumo Falls on the Rwanda - Tanzania border.
</item 10>
=== END ITEM id=90d29a0527d2381e ===

=== ITEM id=951ede31f90e287e ===
Gold sentences and facts:
Sentence 0: Around the start of the 20th century, a growing population of Asian Americans lived in or near Santa Monica and Venice. A Japanese fishing village was located near the Long Wharf while small numbers of Chinese lived or worked in both Santa Monica and Venice. The two ethnic minorities were often viewed differently by White Americans who were often well-disposed towards the Japanese but condescending towards the Chinese. The Japanese village fishermen were an integral economic part of the Santa Monica Bay community.
  Fact 0.0: Around the start of the 20th century, a growing population of Asian Americans lived in or near Santa Monica and Venice.
  Fact 0.1: A Japanese fishing village was located near the Long Wharf.
  Fact 0.2: Small numbers of Chinese lived or worked in both Santa Monica and Venice.
  Fact 0.3: The Japanese and Chinese minorities were often viewed differently by White Americans.
  Fact 0.4: White Americans were often well-disposed towards the Japanese.
  Fact 0.5: White Americans were often condescending towards the Chinese.
  Fact 0.6: The Japanese village fishermen were an integral economic part of the Santa Monica Bay community.
Sentence 1: EmArcy Records is a jazz record label founded in 1954 by Mercury Records, and today a European jazz label owned by Universal Music Group. The name is a phonetic spelling of "MRC", the initials for Mercury Record Company.
  Fact 1.0: EmArcy Records is a jazz record label founded in 1954 by Mercury Records.
  Fact 1.1: EmArcy Records is today a European jazz label owned by Universal Music Group.
  Fact 1.2: The name EmArcy is a phonetic spelling of 'MRC'.
  Fact 1.3: 'MRC' is the initials for Mercury Record Company.
Sentence 2: Study in Brown (EmArcy Records, 1955) is a Clifford Brown and Max Roach album. The album consists predominantly of originals by members of the band. The songs "Lands End", by tenor saxophonist Harold Land, and "Sandu", by Brown, have gone on to become jazz standards. The song "George's Dilemma" is also known as "Ulcer Department". Brown's solo on "Cherokee" is among the most acclaimed solos in jazz.
  Fact 2.0: Study in Brown is a 1955 album released by EmArcy Records.
  Fact 2.1: Study in Brown is a Clifford Brown and Max Roach album.
  Fact 2.2: The album consists predominantly of originals by members of the band.
  Fact 2.3: The song 'Lands End' is by tenor saxophonist Harold Land.
  Fact 2.4: The song 'Sandu' is by Brown.
  Fact 2.5: 'Lands End' and 'Sandu' have gone on to become jazz standards.
  Fact 2.6: The song 'George's Dilemma' is also known as 'Ulcer Department'.
  Fact 2.7: Brown's solo on 'Cherokee' is among the most acclaimed solos in jazz.
Sentence 3: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 3.0: The Right Stuff Records is a reissue record label.
  Fact 3.1: The Right Stuff Records was part of EMI.
  Fact 3.2: EMI is now owned by Universal Music Group.
  Fact 3.3: The Right Stuff Records is based out of Santa Monica, California.

Retrieved items:
<item 1>
Sony Music
ARC was acquired in 1938 by the Columbia Broadcasting System (CBS, which, in turn, had been formed by the Columbia Phonograph Company, but then sold off). ARC
was renamed Columbia Recording Corporation. The Columbia Phonograph Company had international subsidiaries and affiliates such as the Columbia Graphophone
Company in the United Kingdom, but they were sold off prior to CBS acquiring American Columbia. RCA Victor Records executive Ted Wallerstein convinced CBS head
William S. Paley to buy ARC and Paley made Wallerstein head of the newly acquired record company. The renamed company made Columbia its flagship label with Okeh
its subsidiary label while deemphasizing ARC's other labels. This allowed ARC's leased labels Brunswick Records and Vocalion Records to revert to former owner
Warner Bros. which sold the labels to Decca Records. Columbia kept the Brunswick catalogue recorded from December 1931 onward which was reissued on the Columbia
label as well as the Vocalion label material from the same time period which was reissued on the Okeh label.
</item 1>

<item 2>
Study in Brown
Study in Brown (EmArcy Records, 1955) is a Clifford Brown and Max Roach album. The album consists predominantly of originals by members of the band. The songs
"Lands End", by tenor saxophonist Harold Land, and "Sandu", by Brown, have gone on to become jazz standards. The song "George's Dilemma" is also known as "Ulcer
Department". Brown's solo on "Cherokee" is among the most acclaimed solos in jazz.
</item 2>

<item 3>
Detroit
While Blacks/African-Americans comprised only 13 percent of Michigan's population in 2010, they made up nearly 82 percent of Detroit's population. The next
largest population groups were Whites, at 10 percent, and Hispanics, at 6 percent. According to the 2010 Census, segregation in Detroit has decreased in
absolute and in relative terms. In the first decade of the 21st century, about two-thirds of the total black population in metropolitan area resided within the
city limits of Detroit. The number of integrated neighborhoods has increased from 100 in 2000 to 204 in 2010. The city has also moved down the ranking, from
number one most segregated to number four. A 2011 op-ed in The New York Times attributed the decreased segregation rating to the overall exodus from the city,
cautioning that these areas may soon become more segregated. This pattern already happened in the 1970s, when apparent integration was actually a precursor to
white flight and resegregation. Over a 60-year period, white flight occurred in the city.
</item 3>

<item 4>
Race and ethnicity in the United States Census
President Franklin D. Roosevelt promoted a "good neighbor" policy that sought better relations with Mexico. In 1935 a federal judge ruled that three Mexican
immigrants were ineligible for citizenship because they were not white, as required by federal law. Mexico protested, and Roosevelt decided to circumvent the
decision and make sure the federal government treated Hispanics as white. The State Department, the Census Bureau, the Labor Department, and other government
agencies therefore made sure to uniformly classify people of Mexican descent as white. This policy encouraged the League of United Latin American Citizens in
its quest to minimize discrimination by asserting their whiteness.
</item 4>

<item 5>
Nanjing
As in most of eastern China the ethnic makeup of Nanjing is predominantly Han nationality (98.56 percent), with 50 other minority nationalities. In 1999, 77,394
residents belonged to minority nationalities, among which the vast majority (64,832) were Hui nationalities, contributing 83.76 percent to the minority
population. The second and third largest minority groups were Manchu (2,311) and Zhuang (533) nationalities. Most of the minority nationalities resided in
Jianye District, comprising 9.13 percent of the district's population.
</item 5>

<item 6>
Sony Music
In 1929, ARC was founded through a merger of several smaller record companies, which, ultimately, transformed into one enterprise known as SME. In the depths of
the Great Depression, the Columbia Phonograph Company (founded in 1888) in the U.S. (including its Okeh Records subsidiary) was acquired by ARC in 1934.
</item 6>

<item 7>
Chicago Cubs
The Chicago Cubs are an American professional baseball team based in Chicago, Illinois. The Cubs compete in Major League Baseball (MLB) as a member club of the
National League (NL) Central division. The team plays its home games at Wrigley Field, located on the city's North Side. The Cubs are one of two major league
teams in Chicago; the other, the Chicago White Sox, is a member of the American League (AL) Central division. The Cubs, first known as the White Stockings, was
a founding member of the NL in 1876, becoming the Chicago Cubs in 1903.
</item 7>

<item 8>
Multiracial Americans
Some multiracial individuals feel marginalized by U.S. society. For example, when applying to schools or for a job, or when taking standardized tests, Americans
are sometimes asked to check boxes corresponding to race or ethnicity. Typically, about five race choices are given, with the instruction to "check only one."
While some surveys offer an "other" box, this choice groups together individuals of many different multiracial types (ex: European Americans/African-Americans
are grouped with Asian/Native American Indians).
</item 8>

<item 9>
Brown and Roach Incorporated
Brown and Roach Incorporated is an album by American jazz trumpeter Clifford Brown and drummer Max Roach featuring tracks recorded in August 1954 and released
on the EmArcy label.
</item 9>

<item 10>
EmArcy Records
EmArcy Records is a jazz record label founded in 1954 by Mercury Records, and today a European jazz label owned by Universal Music Group. The name is a phonetic
spelling of "MRC", the initials for Mercury Record Company.
</item 10>
=== END ITEM id=951ede31f90e287e ===

=== ITEM id=2ced4d51f1aa8f9f ===
Gold sentences and facts:
Sentence 0: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father, John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
  Fact 0.0: The history of Sacramento, California began with its founding by Samuel Brannan and John Augustus Sutter, Jr.
  Fact 0.1: Sacramento was founded in 1848.
  Fact 0.2: Sacramento was founded around an embarcadero.
  Fact 0.3: John Sutter, Sr. constructed the embarcadero.
  Fact 0.4: The embarcadero is at the confluence of the American and Sacramento Rivers.
  Fact 0.5: John Sutter, Sr. constructed the embarcadero a few years before the founding of Sacramento.
Sentence 1: The Shakespeare Bridge in the Franklin Hills section of Los Angeles, California, was built in 1926. It is made of concrete and decorated in a Gothic style. It was named after famous playwright William Shakespeare and later designated a Los Angeles Historic-Cultural Monument #126 in 1974.
  Fact 1.0: The Shakespeare Bridge is in the Franklin Hills section of Los Angeles, California.
  Fact 1.1: The Shakespeare Bridge was built in 1926.
  Fact 1.2: The Shakespeare Bridge is made of concrete.
  Fact 1.3: The Shakespeare Bridge is decorated in a Gothic style.
  Fact 1.4: The Shakespeare Bridge was named after playwright William Shakespeare.
  Fact 1.5: The Shakespeare Bridge was later designated a Los Angeles Historic-Cultural Monument, #126, in 1974.
Sentence 2: Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American River! ''
  Fact 2.0: In March 1848, rumors of the discovery of gold were confirmed by San Francisco newspaper publisher and merchant Samuel Brannan.
  Fact 2.1: Brannan hurriedly set up a store to sell gold prospecting supplies.
  Fact 2.2: Brannan walked through the streets of San Francisco holding aloft a vial of gold.
  Fact 2.3: Brannan shouted 'Gold! Gold! Gold from the American River!'
Sentence 3: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified School District, and was formerly part of the Grant Unified School District.
  Fact 3.0: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA.
  Fact 3.1: Rio Linda High School has an enrollment of 2,035 students.
  Fact 3.2: Rio Linda High School is part of the Twin Rivers Unified School District.
  Fact 3.3: Rio Linda High School was formerly part of the Grant Unified School District.

Retrieved items:
<item 1>
California Gold Rush
Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store
to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American
River! ''
</item 1>

<item 2>
Shakespeare Bridge
The Shakespeare Bridge in the Franklin Hills section of Los Angeles, California, was built in 1926. It is made of concrete and decorated in a Gothic style. It
was named after famous playwright William Shakespeare and later designated a Los Angeles Historic-Cultural Monument #126 in 1974.
</item 2>

<item 3>
Colorado Territory
A group of Cherokee crossed the South Platte and Cache la Poudre River valleys on their way to California in 1848 during the California Gold Rush. They reported
finding trace amounts of gold in the South Platte and its tributaries as they passed along the mountains. In the south, in the San Luis Valley, early Mexican
families established themselves in large land grants (later contested by the U.S.) from the Mexican government.
</item 3>

<item 4>
Bridge of the Gods (land bridge)
The Bridge of the Gods was a natural dam created by the Bonneville Slide, a major landslide that dammed the Columbia River near present-day Cascade Locks,
Oregon in the Pacific Northwest of the United States. The river eventually breached the bridge and washed much of it away, but the event is remembered in local
legends of the Native Americans as the "Bridge of the Gods".
</item 4>

<item 5>
San Francisco
San Francisco is located on the West Coast of the United States at the north end of the San Francisco Peninsula and includes significant stretches of the
Pacific Ocean and San Francisco Bay within its boundaries. Several picturesque islands—Alcatraz, Treasure Island and the adjacent Yerba Buena Island, and small
portions of Alameda Island, Red Rock Island, and Angel Island—are part of the city. Also included are the uninhabited Farallon Islands, offshore in the Pacific
Ocean. The mainland within the city limits roughly forms a "seven-by-seven-mile square", a common local colloquialism referring to the city's shape, though its
total area, including water, is nearly .
</item 5>

<item 6>
Aurora Bridge
The Aurora Bridge (officially called the George Washington Memorial Bridge) is a cantilever and truss bridge that carries State Route 99 (Aurora Avenue North)
over the west end of Seattle's Lake Union and connects Queen Anne and Fremont. The bridge is located just east of the Fremont Cut, which itself is spanned by
the Fremont Bridge.
</item 6>

<item 7>
Gold Creek, Idaho
Gold Creek is an unincorporated community in Shoshone County, Idaho, United States. Gold Creek is located on the St. Joe River southeast of Wallace.
</item 7>

<item 8>
Richmond Bridge, London
Richmond Bridge is an 18th-century stone arch bridge that crosses the River Thames at Richmond, connecting the two halves of the present-day London Borough of
Richmond upon Thames. It was designed by James Paine and Kenton Couse.
</item 8>

<item 9>
Merchants Bridge
The Merchants Bridge, officially the Merchants Memorial Mississippi Rail Bridge, is a rail bridge crossing the Mississippi River between St. Louis, Missouri,
and Venice, Illinois. The bridge is owned by the Terminal Railroad Association of St. Louis. It opened in May 1889 and crossed the river north of the Eads
Bridge.
</item 9>

<item 10>
Springfield, Illinois
Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by
trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the
northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading
opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the
public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon
Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself
up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate.
</item 10>
=== END ITEM id=2ced4d51f1aa8f9f ===

=== ITEM id=2135f612cc726302 ===
Gold sentences and facts:
Sentence 0: Paula Santiago (born 1969 in Guadalajara) is a Mexican mixed media artist whose works have been displayed at the Monterrey Museum of Modern Art and several galleries in Europe and North America. Most of her work stands out by being made with her own blood and hair.
  Fact 0.0: Paula Santiago was born in 1969 in Guadalajara.
  Fact 0.1: Paula Santiago is a Mexican mixed media artist.
  Fact 0.2: Paula Santiago's works have been displayed at the Monterrey Museum of Modern Art.
  Fact 0.3: Paula Santiago's works have been displayed at several galleries in Europe and North America.
  Fact 0.4: Most of Paula Santiago's work is made with her own blood and hair.
Sentence 1: Sebastian Cabot (Italian and , ; , "Gaboto" or "Cabot"; 1474 – December 1557) was an Italian explorer, likely born in the Venetian Republic. He was the son of Italian explorer John Cabot (Giovanni Caboto) and his Venetian wife Mattea.
  Fact 1.0: Sebastian Cabot was an Italian explorer.
  Fact 1.1: Sebastian Cabot was likely born in the Venetian Republic.
  Fact 1.2: Sebastian Cabot lived from 1474 to December 1557.
  Fact 1.3: Sebastian Cabot was also known as "Gaboto" or "Cabot".
  Fact 1.4: Sebastian Cabot was the son of Italian explorer John Cabot (Giovanni Caboto).
  Fact 1.5: Sebastian Cabot's mother was Mattea, the Venetian wife of John Cabot.
Sentence 2: Hugo Casillas (born December 8, 1981 in Guadalajara, Jalisco) is a Mexican soccer player who currently plays defense for Anaheim Bolts of the Professional Arena Soccer League.
  Fact 2.0: Hugo Casillas was born on December 8, 1981 in Guadalajara, Jalisco.
  Fact 2.1: Hugo Casillas is a Mexican soccer player.
  Fact 2.2: Hugo Casillas currently plays defense for Anaheim Bolts of the Professional Arena Soccer League.
Sentence 3: John Cabot (Italian: Giovanni Caboto; c. 1450 -- c. 1500) was a Venetian navigator and explorer whose 1497 discovery of the coast of North America under the commission of Henry VII of England was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century. To mark the celebration of the 500th anniversary of Cabot's expedition, both the Canadian and British governments elected Cape Bonavista, Newfoundland, as representing Cabot's first landing site. However, alternative locations have also been proposed.
  Fact 3.0: John Cabot (Giovanni Caboto) lived from about 1450 to about 1500.
  Fact 3.1: John Cabot was a Venetian navigator and explorer.
  Fact 3.2: John Cabot's 1497 discovery of the coast of North America was made under the commission of Henry VII of England.
  Fact 3.3: John Cabot's 1497 discovery was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century.
  Fact 3.4: Both the Canadian and British governments elected Cape Bonavista, Newfoundland, as representing Cabot's first landing site, to mark the 500th anniversary of Cabot's expedition.
  Fact 3.5: Alternative locations for Cabot's first landing site have also been proposed.

Retrieved items:
<item 1>
Sebastian Cabot (explorer)
Sebastian Cabot (Italian and , ; , "Gaboto" or "Cabot"; 1474 – December 1557) was an Italian explorer, likely born in the Venetian Republic. He was the son of
Italian explorer John Cabot (Giovanni Caboto) and his Venetian wife Mattea.
</item 1>

<item 2>
Exploration of North America
Italian navigator and explorer Giovanni Caboto (known in English as John Cabot) is credited with the discovery of continental North America on June 24, 1497,
under the commission of Henry VII of England. Though the exact location of his discovery remains disputed, the Canadian and United Kingdom governments' official
position is that he landed on the island of Newfoundland. The English presence through Giovanni Caboto was signaled in Juan de la Cosa's map of 1500.
</item 2>

<item 3>
Hugo Casillas
Hugo Casillas (born December 8, 1981 in Guadalajara, Jalisco) is a Mexican soccer player who currently plays defense for Anaheim Bolts of the Professional Arena
Soccer League.
</item 3>

<item 4>
Francisco de Eliza
Francisco de Eliza y Reventa (1759 – February 19, 1825) was a Spanish naval officer, navigator, and explorer. He is remembered mainly for his work in the
Pacific Northwest. He was the commandant of the Spanish post in Nootka Sound on Vancouver Island, and led or dispatched several exploration voyages in the
region, including the Strait of Juan de Fuca and the Strait of Georgia.
</item 4>

<item 5>
History of the west coast of North America
Explorers flying the flag of Spain reached the New World beginning in 1492 with the discovery of America by Christopher Columbus. Spanish expeditions colonized
and explored vast areas in North and South America following the grants of the Pope (contained in the 1493 papal bull Inter caetera) and rights contained in the
1494 Treaty of Tordesillas and 1529 Treaty of Zaragoza. These formal acts gave Spain the exclusive rights to colonize the entire Western Hemisphere (excluding
eastern Brazil), including all of the west coast of North America. The first European expedition to actually reach the west coast was led by the Spaniard Vasco
Núñez de Balboa, who reached the Pacific coast of Panama in 1513. In an act of enduring historical importance, Balboa claimed the Pacific Ocean for the Spanish
Crown, as well as all adjoining land and islands. This act gave Spain exclusive sovereignty and navigation rights over the entire west coast of North America.
</item 5>

<item 6>
Thomas Cavendish
Sir Thomas Cavendish (19 September 1560 – May 1592) was an English explorer and a privateer known as "The Navigator" because he was the first who deliberately
tried to emulate Sir Francis Drake and raid the Spanish towns and ships in the Pacific and return by circumnavigating the globe. While members of Magellan's,
Loaisa's, Drake's, and Loyola's expeditions had preceded Cavendish in circumnavigating the globe, it had not been their intent at the outset. His first trip and
successful circumnavigation made him rich from captured Spanish gold, silk and treasure from the Pacific and the Philippines. His richest prize was the captured
600 ton sailing ship the Manila Galleon "Santa Ana" (also called "Santa Anna"). He was knighted by Queen Elizabeth I of England after his return. He later set
out for a second raiding and circumnavigation trip but was not as fortunate and died at sea at the age of 31.
</item 6>

<item 7>
Pedro Álvares Cabral
Pedro Álvares Cabral (European Portuguese: (ˈpeðɾu ˈaɫvɐr (ɨ) ʃ kɐˈβɾaɫ) or Brazilian Portuguese: (ˈpedɾu ˈawvaɾis kaˈbɾaw); c. 1467 or 1468 -- c. 1520) was a
Portuguese nobleman, military commander, navigator and explorer regarded as the European discoverer of Brazil. In 1500 Cabral conducted the first substantial
exploration of the northeast coast of South America and claimed it for Portugal. While details of Cabral's early life remain unclear, it is known that he came
from a minor noble family and received a good education. He was appointed to head an expedition to India in 1500, following Vasco da Gama's newly - opened route
around Africa. The undertaking had the aim of returning with valuable spices and of establishing trade relations in India -- bypassing the monopoly on the spice
trade then in the hands of Arab, Turkish and Italian merchants.
</item 7>

<item 8>
John Cabot
John Cabot (Italian: Giovanni Caboto; c. 1450 -- c. 1500) was a Venetian navigator and explorer whose 1497 discovery of the coast of North America under the
commission of Henry VII of England was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century. To
mark the celebration of the 500th anniversary of Cabot's expedition, both the Canadian and British governments elected Cape Bonavista, Newfoundland, as
representing Cabot's first landing site. However, alternative locations have also been proposed.
</item 8>

<item 9>
Portugal
Portugal spearheaded European exploration of the world and the Age of Discovery. Prince Henry the Navigator, son of King João I, became the main sponsor and
patron of this endeavour. During this period, Portugal explored the Atlantic Ocean, discovering several Atlantic archipelagos like the Azores, Madeira, and Cape
Verde, explored the African coast, colonized selected areas of Africa, discovered an eastern route to India via the Cape of Good Hope, discovered Brazil,
explored the Indian Ocean, established trading routes throughout most of southern Asia, and sent the first direct European maritime trade and diplomatic
missions to China and Japan.
</item 9>

<item 10>
Vicente Yáñez Pinzón
Vicente Yáñez Pinzón (; Palos de la Frontera, Spain, c. 1462 – after 1514) was a Spanish navigator, explorer, and "conquistador", the younger of the Pinzón
brothers. Along with his older brother, Martín Alonso Pinzón ("c." 1441 – "c." 1493), who captained the "Pinta", he sailed with Christopher Columbus on the
first voyage to the New World, in 1492, as captain of the "Niña".
</item 10>
=== END ITEM id=2135f612cc726302 ===
