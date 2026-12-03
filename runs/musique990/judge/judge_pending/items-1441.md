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

=== ITEM id=a49c4e3b36460cb8 ===
Gold sentences and facts:
Sentence 0: Bon "John" Phan (born October 10, 1974 in Da Nang, Vietnam) is a Vietnamese-American professional poker player based in Stockton, California who is a two time World Series of Poker bracelet winner and is a winner and four time final tablist of World Poker Tour Championships.
  Fact 0.0: Bon 'John' Phan was born on October 10, 1974 in Da Nang, Vietnam.
  Fact 0.1: Bon 'John' Phan is a Vietnamese-American professional poker player.
  Fact 0.2: Bon 'John' Phan is based in Stockton, California.
  Fact 0.3: Bon 'John' Phan is a two-time World Series of Poker bracelet winner.
  Fact 0.4: Bon 'John' Phan is a winner of the World Poker Tour Championships.
  Fact 0.5: Bon 'John' Phan is a four-time final tablist of the World Poker Tour Championships.
Sentence 1: South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa District), and Spratly Islands (Trường Sa District), are also part of this region.
  Fact 1.0: South Central Coast is one of the regions of Vietnam.
  Fact 1.1: South Central Coast consists of the independent municipality of Da Nang and seven other provinces.
  Fact 1.2: The southern provinces Ninh Thuan and Binh Thuan are sometimes seen as part of the Southeast region.
  Fact 1.3: The Paracel Islands (Hoang Sa District) are part of the South Central Coast region.
  Fact 1.4: The Spratly Islands (Truong Sa District) are part of the South Central Coast region.
Sentence 2: The Cái River () is a river of Vietnam. It flows through Khánh Hòa Province and Đắk Lắk Province. The river has a basin area of 1904 km².
  Fact 2.0: The Cai River is a river of Vietnam.
  Fact 2.1: The Cai River flows through Khanh Hoa Province.
  Fact 2.2: The Cai River flows through Dak Lak Province.
  Fact 2.3: The Cai River has a basin area of 1904 square kilometres.

Retrieved items:
<item 1>
Nam Khan
Nam Khan is a river in Laos. It flows through Luang Prabang. It is a major tributary of the river Mekong, with which it joins at Luang Prabang.
</item 1>

<item 2>
Lâm Đồng Province
Lâm Đồng () is a province located in the Central Highlands () region of Vietnam. Its capital is Da Lat. Lâm Đồng borders Khánh Hòa Province and Ninh Thuận
Province to the east, Đồng Nai Province to the southwest, Bình Thuận Province to the southeast, Đắk Lắk Province to the north, and Đắk Nông Province to the
northwest. It is the only Central Highlands province which does not share its western border with Cambodia.
</item 2>

<item 3>
Phù Yên District
Phú Yên is a rural district of Sơn La Province in the Northwest region of Vietnam. As of 2003, the district had a population of 103,459. The district covers an
area of 1,227 km². The district capital lies at Phú Yên.
</item 3>

<item 4>
Khong Island
Khong Island or Don Khong is the largest island and the seat of administration in the Si Phan Don riverine archipelago located in the Mekong River, Khong
District, Champasak Province, southern Laos.
</item 4>

<item 5>
Ban Kenpha
Ban Kenpha is a village in Houaphanh Province, northeastern Laos. It is to the northeast of Vieng Kham, not far from Muang Xon.
</item 5>

<item 6>
Nanjing
The area around Nanjing is called Hsiajiang (下江, Downstream River) region, with Jianghuai (江淮) stressing northern part and Jiangzhe (江浙) stressing southern
part. The region is also known as Dongnan (東南, South East, the Southeast) and Jiangnan (江南, River South, south of Yangtze).
</item 6>

<item 7>
Mueang Phan
Mueang Phan () is a village and "tambon" (subdistrict) of Phan District, in Chiang Rai Province, Thailand. In 2005 it had a total population of 19,326 people.
The "tambon" contains 25 villages.
</item 7>

<item 8>
Sa Thầy District
Sa Thầy is a rural district of Kon Tum Province in the Central Highlands region of Vietnam. This is a very mountainous district, with many hydro electric dam
projects located along the major rivers. The district has one of the lowest population densities in Vietnam. As of 2003 the district had a population of 29,605.
The district covers an area of 2,412 km². The district capital lies at Sa Thầy.
</item 8>

<item 9>
Mount Cẩn
núi Cẩn is a mountain of the Xuân Sơn National Park in Phú Thọ Province in northern Vietnam. It is the third highest point in the park at 1144 metres. The Park
also contains núi Voi and núi Ten.
</item 9>

<item 10>
Ban Pha Tang
Ban Pha Tang or Ban Phatang is a small town in Vientiane Province, Laos. It is located north along Route 13 from Vang Vieng, north of Ban Pakpo, on the bank of
the Nam Song River. From Ban Pha Tang, the road climbs steeply to Ban Phahom, Ban Thieng and Muang Kasi. Lonely Planet describes it as a "pretty riverside
village named after Pha Tang, a towering limestone cliff. The town's bridge offers a very photogenic view of its namesake." Phatang Resort lies to the south of
the settlement.
</item 10>

<item 11>
Cả River
The Cả River (Laotian: Nam Khan, Vietnamese: Sông Cả or better known as sông Lam or Lam River wikt:蓝) is a river in mainland Southeast Asia. It originates in
the Loi Mountains of Laos, crossing Laos's Xiangkhouang Province, Vietnam's Nghệ An and Hà Tĩnh provinces and empties into the Gulf of Tonkin, on the North
Central Coast of Vietnam, after a 512 km journey. The Cả River zone is classified as 300 km by the Vietnam Geographical Survey. The Bến Thủy bridge, crossing
into Bến Thủy, Vinh, crosses the Cả River on its Cửa Hội estuary.
</item 11>

<item 12>
Khong District, Laos
Khong is a district ("muang") of Champassack Province in southwestern Laos. The district borders Cambodia in the far south and is famous for the Khonephapheng
Waterfalls and the Si Phan Don (4000 Islands) area.
</item 12>

<item 13>
Thới Bình District
Thới Bình is a rural district of Cà Mau Province in the Mekong Delta region of Vietnam. As of 2003 the district had a population of 138,763. The district covers
an area of 631 km². The district capital lies at Thới Bình. Thới Bình borders U Minh District to the west, Kiên Giang Province to the north, Bạc Liêu Province
to the east and northeast, and Cà Mau to the south.
</item 13>

<item 14>
John Phan
Bon "John" Phan (born October 10, 1974 in Da Nang, Vietnam) is a Vietnamese-American professional poker player based in Stockton, California who is a two time
World Series of Poker bracelet winner and is a winner and four time final tablist of World Poker Tour Championships.
</item 14>

<item 15>
Northeast (Vietnam)
The northern part junction with Vietnam-China border are the plateau (highland) turns from west to east are: Bắc Hà, Quản Bạ, Đồng Văn. Two first plateau has an
average elevation of 1000-1200m. Đồng Văn Plateau is 1600m. River and stream flowing through the plateau created a long and deep canyons. There are also some
small plain, which is Thất Khê, Lạng Sơn, Lộc Bình, Cao Bằng.
</item 15>

<item 16>
Phan Huy Quát
Phan Huy Quát (Hà Tĩnh Province, 12 June 1908 – 27 April 1979) served as acting Prime Minister of the State of Vietnam and also as Prime Minister of the
Republic of Vietnam.
</item 16>

<item 17>
An Phú District
An Phú is a district of An Giang Province in the Mekong Delta region of Vietnam on the border with Cambodia. An Phú juts out at the western edge of Vietnam into
Cambodia. As of 2003 the district had a population of 178,613. The district covers an area of 226 km². The district capital lies at An Phú town.
</item 17>

<item 18>
South Central Coast
South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven
other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa
District), and Spratly Islands (Trường Sa District), are also part of this region.
</item 18>

<item 19>
Cái River
The Cái River () is a river of Vietnam. It flows through Khánh Hòa Province and Đắk Lắk Province. The river has a basin area of 1904 km².
</item 19>

<item 20>
Muang Kham, Chiang Rai
Muang Kham () is a village and "tambon" (subdistrict) of Phan District, in Chiang Rai Province, Thailand. In 2005 it had a total population of 8837 people. The
"tambon" contains 17 villages.
</item 20>
=== END ITEM id=a49c4e3b36460cb8 ===

=== ITEM id=180ccb23469ef095 ===
Gold sentences and facts:
Sentence 0: The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
  Fact 0.0: The regions in their inventory were Assyria.
  Fact 0.1: The regions in their inventory were Chaldea.
  Fact 0.2: The regions in their inventory were Mesopotamia.
  Fact 0.3: The regions in their inventory were Persia.
  Fact 0.4: The regions in their inventory were Armenia.
  Fact 0.5: The regions in their inventory were Egypt.
  Fact 0.6: The regions in their inventory were Arabia.
  Fact 0.7: The regions in their inventory were Syria.
  Fact 0.8: The regions in their inventory were Palestine.
  Fact 0.9: The regions in their inventory were Ethiopia.
  Fact 0.10: The regions in their inventory were Caucasus.
  Fact 0.11: The regions in their inventory were Libya.
  Fact 0.12: The regions in their inventory were Anatolia.
  Fact 0.13: The regions in their inventory were Abyssinia.
  Fact 0.14: India is explicitly excluded.
  Fact 0.15: The Balkans are not mentioned.
Sentence 1: The main representatives of the new style, often referred to as ars nova as opposed to the ars antiqua, were the composers Philippe de Vitry and Guillaume de Machaut. In Italy, where the Provençal troubadours had also found refuge, the corresponding period goes under the name of trecento, and the leading composers were Giovanni da Cascia, Jacopo da Bologna and Francesco Landini. Prominent reformer of Orthodox Church music from the first half of 14th century was John Kukuzelis; he also introduced a system of notation widely used in the Balkans in the following centuries.
  Fact 1.0: The main representatives of the new style were Philippe de Vitry and Guillaume de Machaut.
  Fact 1.1: The new style is often referred to as ars nova, as opposed to ars antiqua.
  Fact 1.2: In Italy, the Provençal troubadours had also found refuge.
  Fact 1.3: In Italy, the corresponding period goes under the name of trecento.
  Fact 1.4: The leading composers of the Italian trecento were Giovanni da Cascia, Jacopo da Bologna and Francesco Landini.
  Fact 1.5: A prominent reformer of Orthodox Church music from the first half of the 14th century was John Kukuzelis.
  Fact 1.6: John Kukuzelis introduced a system of notation widely used in the Balkans in the following centuries.

Retrieved items:
<item 1>
Paris
In the late 12th-century, a school of polyphony was established at the Notre-Dame. A group of Parisian aristocrats, known as Trouvères, became known for their
poetry and songs. Troubadors were also popular. During the reign of Francois I, the lute became popular in the French court, and a national musical printing
house was established. During the Renaissance era, the French Boleroroyals "disported themselves in masques, ballets, allegorical dances, recitals, and opera
and comedy". Baroque-era composers include Jean-Baptiste Lully, Jean-Philippe Rameau, and François Couperin and were popular. The Conservatoire de Musique de
Paris was founded in 1795. By 1870, Paris had become an important centre for symphony, ballet and operatic music.
</item 1>

<item 2>
Hampartsoum Limondjian
Using his own system, Hampartsoum Limondjian transcribed most of 18th century Turkish music compositions in a collection of six books, which he presented to
Selim III. Only two of the originals survive to date and are preserved at the Istanbul Municipal Conservatory Library. As the dominant notation for Turkish and
Armenian music, the Hamparsum notation was instrumental in the transcription and survival of thousands of pieces of music, and was surpassed only in modern
times in its use for Turkish classical music. The notation system is still in use by the Armenian Apostolic Church.
</item 2>

<item 3>
Classical music
Many of the instruments used to perform medieval music still exist, but in different forms. Medieval instruments included the wood flute (which in the 21st
century is made of metal), the recorder and plucked string instruments like the lute. As well, early versions of the organ, fiddle (or vielle), and trombone
(called the sackbut) existed. Medieval instruments in Europe had most commonly been used singly, often self accompanied with a drone note, or occasionally in
parts. From at least as early as the 13th century through the 15th century there was a division of instruments into haut (loud, shrill, outdoor instruments) and
bas (quieter, more intimate instruments).
</item 3>

<item 4>
Gorleston Psalter
The Gorleston Psalter (British Library Manuscript Additional 49622) is a 14th-century manuscript notable for containing early music instruction and for its
humorous marginalia.
</item 4>

<item 5>
Ernest G. McClain
Ernest Glenn McClain (August 6, 1918 Massillon, Ohio - April 25, 2014 Washington, DC) was professor emeritus of music at Brooklyn College. McClain is known for
his efforts to establish the ancient mathematical discipline of music as the means to unlock the deepest meaning of history's great religious and philosophical
texts. His writings offer a musical-mathematical explanation of crucial passages in texts of world literature, including the Bible, the Rig Veda, the Egyptian
Book of the Dead, and Plato. All of these passages deal with numbers that he claimed had either been ignored or misinterpreted throughout the centuries.
McClain's explanation is based on the meanings of these numbers within the context of the quadrivium, the four ancient mathematical disciplines of arithmetic,
music, geometry and astronomy. His discovery of identical or similar numbers and parallel mathematical constructs in Sumer, Egypt, Babylon, Palestine and
Greece, suggests the historical continuity of a common spiritual tradition linking the microcosm of the soul to the macrocosm of the universe. His work provides
much of the missing mathematical detail for what scholars often call the Music of the Spheres.
</item 5>

<item 6>
Classical music
The key characteristic of classical music that distinguishes it from popular music and folk music is that the repertoire tends to be written down in musical
notation, creating a musical part or score. This score typically determines details of rhythm, pitch, and, where two or more musicians (whether singers or
instrumentalists) are involved, how the various parts are coordinated. The written quality of the music has enabled a high level of complexity within them: J.S.
Bach's fugues, for instance, achieve a remarkable marriage of boldly distinctive melodic lines weaving in counterpoint yet creating a coherent harmonic logic
that would be impossible in the heat of live improvisation. The use of written notation also preserves a record of the works and enables Classical musicians to
perform music from many centuries ago. Musical notation enables 2000s-era performers to sing a choral work from the 1300s Renaissance era or a 1700s Baroque
concerto with many of the features of the music (the melodies, lyrics, forms, and rhythms) being reproduced.
</item 6>

<item 7>
Classical music
Burgh (2006), suggests that the roots of Western classical music ultimately lie in ancient Egyptian art music via cheironomy and the ancient Egyptian orchestra,
which dates to 2695 BC. This was followed by early Christian liturgical music, which itself dates back to the Ancient Greeks[citation needed]. The development
of individual tones and scales was made by ancient Greeks such as Aristoxenus and Pythagoras. Pythagoras created a tuning system and helped to codify musical
notation. Ancient Greek instruments such as the aulos (a reed instrument) and the lyre (a stringed instrument similar to a small harp) eventually led to the
modern-day instruments of a classical orchestra. The antecedent to the early period was the era of ancient music before the fall of the Roman Empire (476 AD).
Very little music survives from this time, most of it from ancient Greece.
</item 7>

<item 8>
Late Middle Ages
The main representatives of the new style, often referred to as ars nova as opposed to the ars antiqua, were the composers Philippe de Vitry and Guillaume de
Machaut. In Italy, where the Provençal troubadours had also found refuge, the corresponding period goes under the name of trecento, and the leading composers
were Giovanni da Cascia, Jacopo da Bologna and Francesco Landini. Prominent reformer of Orthodox Church music from the first half of 14th century was John
Kukuzelis; he also introduced a system of notation widely used in the Balkans in the following centuries.
</item 8>

<item 9>
Classical music
It is in this time that the notation of music on a staff and other elements of musical notation began to take shape. This invention made possible the separation
of the composition of a piece of music from its transmission; without written music, transmission was oral, and subject to change every time it was transmitted.
With a musical score, a work of music could be performed without the composer's presence. The invention of the movable-type printing press in the 15th century
had far-reaching consequences on the preservation and transmission of music.
</item 9>

<item 10>
Classical music
Some critics express the opinion that it is only from the mid-19th century, and especially in the 20th century, that the score began to hold such a high
significance. Previously, improvisation (in preludes, cadenzas and ornaments), rhythmic flexibility (e.g., tempo rubato), improvisatory deviation from the score
and oral tradition of playing was integral to the style. Yet in the 20th century, this oral tradition and passing on of stylistic features within classical
music disappeared. Instead, musicians tend to use just the score to play music. Yet, even with the score providing the key elements of the music, there is
considerable controversy about how to perform the works. Some of this controversy relates to the fact that this score-centric approach has led to performances
that emphasize metrically strict block-rhythms (just as the music is notated in the score).
</item 10>
=== END ITEM id=180ccb23469ef095 ===

=== ITEM id=3f27e14ba9d7bc24 ===
Gold sentences and facts:
Sentence 0: Sahibzada Jujhar Singh (14 March 1691 – 22 December 1705), the second son of Guru Gobind Singh, was born to Mata Jito at Anandpur Sahib. This event is now celebrated on April 9 each year according to the Nanakshahi Calendar).
  Fact 0.0: Sahibzada Jujhar Singh was born on 14 March 1691.
  Fact 0.1: Sahibzada Jujhar Singh died on 22 December 1705.
  Fact 0.2: Sahibzada Jujhar Singh was the second son of Guru Gobind Singh.
  Fact 0.3: Sahibzada Jujhar Singh was born to Mata Jito at Anandpur Sahib.
  Fact 0.4: The birth of Sahibzada Jujhar Singh is celebrated on April 9 each year according to the Nanakshahi Calendar.
Sentence 1: About three kilometers east of Takht Sri Harmandir Sahib is where Guru Tegh Bahadur first alighted in a garden (bagh) belonging to Nawabs Rahim Bakhsh and Karim Bakhsh, nobles of Patna, and where the sangat of Patna along with the young Guru Gobind Singh came out to receive him back from his four-year-long odyssey. A shrine commemorative of the first meeting of Tegh Bahadur and Gobind Singh was established here. Its present building was constructed during the 1970s and 1980s. An old well which is still in use and a dried stump of the Imli tree under which the sangat met Guru Tegh Bahadur still exists.
  Fact 1.0: A shrine lies about three kilometers east of Takht Sri Harmandir Sahib.
  Fact 1.1: Guru Tegh Bahadur first alighted in a garden (bagh) at that location.
  Fact 1.2: The garden belonged to Nawabs Rahim Bakhsh and Karim Bakhsh, nobles of Patna.
  Fact 1.3: The sangat of Patna, along with the young Guru Gobind Singh, came out to receive Guru Tegh Bahadur back from his four-year-long odyssey at that garden.
  Fact 1.4: A shrine commemorating the first meeting of Tegh Bahadur and Gobind Singh was established at that location.
  Fact 1.5: The present building of the shrine was constructed during the 1970s and 1980s.
  Fact 1.6: An old well, still in use, is at the shrine.
  Fact 1.7: A dried stump of the Imli tree, under which the sangat met Guru Tegh Bahadur, still exists.

Retrieved items:
<item 1>
List of chief ministers of Punjab (India)
A brief interlude under Surjit Singh Barnala followed, after which three Congress - led governments took office -- led by Beant Singh from 1992 to 1995,
Harcharan Singh Brar from 1995 to 1996 and Rajinder Kaur Bhattal from 1996 to 1997. Upon taking office, Rajinder Kaur Bhattal became the first female chief
minister of Punjab and overall the 8th female chief minister in India.
</item 1>

<item 2>
List of chief ministers of Punjab (India)
The first chief minister of the newly re-configured state was Giani Gurmukh Singh Musafir who led a Congress government from the Vidhan Parishad, one of only
two to have done so. In the 1967 elections, he was voted out of power in favour of the Akali Das Sant Fateh Singh Group whose leader Gurnam Singh became the
first non-Congress chief minister. Gurnam Singh's government was succeeded by three short - lived Akali Dal governments -- Lachhman Singh Gill's government for
less than a year and for a little more than a year under the returning Gurnam Singh and Parkash Singh Badal. After 272 days under President's rule, the Congress
party returned to power under future President Zail Singh. In 1977, Parkash Singh Badal became the chief minister for the second time. Darbara Singh became
chief minister in 1980 and remained in office for three years before a long period under President's rule.
</item 2>

<item 3>
Jujhar Singh
Sahibzada Jujhar Singh (14 March 1691 – 22 December 1705), the second son of Guru Gobind Singh, was born to Mata Jito at Anandpur Sahib. This event is now
celebrated on April 9 each year according to the Nanakshahi Calendar).
</item 3>

<item 4>
Gurdwara Guru ka Bagh
About three kilometers east of Takht Sri Harmandir Sahib is where Guru Tegh Bahadur first alighted in a garden (bagh) belonging to Nawabs Rahim Bakhsh and Karim
Bakhsh, nobles of Patna, and where the sangat of Patna along with the young Guru Gobind Singh came out to receive him back from his four-year-long odyssey. A
shrine commemorative of the first meeting of Tegh Bahadur and Gobind Singh was established here. Its present building was constructed during the 1970s and
1980s. An old well which is still in use and a dried stump of the Imli tree under which the sangat met Guru Tegh Bahadur still exists.
</item 4>

<item 5>
Punjab, Pakistan
The Punjabis followed a diverse plethora of faiths, mainly comprising Hinduism[citation needed] , when the Muslim Umayyad army led by Muhammad bin Qasim
conquered Sindh and Southern Punjab in 712, by defeating Raja Dahir. The Umayyad Caliphate was the second Islamic caliphate established after the death of
Muhammad. It was ruled by the Umayyad dynasty, whose name derives from Umayya ibn Abd Shams, the great-grandfather of the first Umayyad caliph. Although the
Umayyad family originally came from the city of Mecca, their capital was Damascus. Muhammad bin Qasim was the first to bring message of Islam to the population
of Punjab.[citation needed] Punjab was part of different Muslim Empires consisting of Afghans and Turkic peoples in co-operation with local Punjabi tribes and
others.[citation needed] In the 11th century, during the reign of Mahmud of Ghazni, the province became an important centre with Lahore as its second
capital[citation needed] of the Ghaznavid Empire based out of Afghanistan.
</item 5>

<item 6>
Punjab, Pakistan
The major and native language spoken in the Punjab is Punjabi (which is written in a Shahmukhi script in Pakistan) and Punjabis comprise the largest ethnic
group in country. Punjabi is the provincial language of Punjab. There is not a single district in the province where Punjabi language is mother-tongue of less
than 89% of population. The language is not given any official recognition in the Constitution of Pakistan at the national level. Punjabis themselves are a
heterogeneous group comprising different tribes, clans (Urdu: برادری‎) and communities. In Pakistani Punjab these tribes have more to do with traditional
occupations such as blacksmiths or artisans as opposed to rigid social stratifications. Punjabi dialects spoken in the province include Majhi (Standard),
Saraiki and Hindko. Saraiki is mostly spoken in south Punjab, and Pashto, spoken in some parts of north west Punjab, especially in Attock District and Mianwali
District.
</item 6>

<item 7>
Niels Juel
Niels Juel was born the son of Erik Juel and Sophie Sehested, both of whom were descended from Danish nobility, who lived in Jutland where the father had a
career as a local functionary and judge. He was the brother of the diplomat Jens Juel (1631–1700). Niels Juel was born in Christiania, Norway, where his family
sought refuge during the 1627 invasion of Jutland during the Thirty Years' War, while his father took part in the defense of the country at home. The following
year after the occupation had ended, the family was reunited in Jutland. From 1635 to 1642, Juel was brought up by his aunt Karen Sehested (1606–1672) at the
Stenalt estate near Randers.
</item 7>

<item 8>
Punjab, Pakistan
Maharaja Ranjit Singh's death in the summer of 1839 brought political chaos and the subsequent battles of succession and the bloody infighting between the
factions at court weakened the state. Relationships with neighbouring British territories then broke down, starting the First Anglo-Sikh War; this led to a
British official being resident in Lahore and the annexation in 1849 of territory south of the Satluj to British India. After the Second Anglo-Sikh War in 1849,
the Sikh Empire became the last territory to be merged into British India. In Jhelum 35 British soldiers of HM XXIV regiment were killed by the local resistance
during the Indian Rebellion of 1857.[citation needed]
</item 8>

<item 9>
Julia the Younger
Julia the Younger was not a member of the Julian gens by birth: being the daughter of Marcus Vipsanius Agrippa made her a "Vipsania Agrippina" by birth,
although there are no contemporary sources that show that that name was ever used for her. She came to belong to the household of the Julio-Claudian dynasty as
she was raised and instructed by her maternal grandfather Augustus. Further, Augustus adopted Tiberius as his son (and heir), while Tiberius was remarried to
Julia the Elder. Augustus became something of a "paternal" grandfather to Julia the Elder's children, too, including Julia the Younger. A "formal" adoption "in
the family of the Caesars" among the offspring of Agrippa and Julia the Elder is however only recorded regarding Vipsania Julia's brothers Gaius Vipsanius
Agrippa—hence Gaius Julius Caesar—and Lucius Vipsanius Agrippa—hence Lucius Julius Caesar.
</item 9>

<item 10>
Liu Ju
Liu Ju (; 128–91 BC), formally known as Crown Prince Wei (衛太子) and posthumously as Crown Prince Li (戾太子, literally "the Unrepentant Crown Prince") was a Western
Han Dynasty crown prince. He was the eldest son and the heir apparent to his father, Emperor Wu of Han, until his death at age 38 during the political turmoil
in 91 BC. Contrary to his less-than-flattering posthumous name, Liu Ju was generally regarded by historians as a well-mannered, benevolent, morally upright man
who, by circumstances out of his control, was forced into an uprising against his father's army and died as a consequence of the rebellion.
</item 10>
=== END ITEM id=3f27e14ba9d7bc24 ===

=== ITEM id=2c130e68b326d5a4 ===
Gold sentences and facts:
Sentence 0: Instead, Nanjing, as a popular tourist destination, hosts a series of government-organised events throughout the year. The annual International Plum Blossom Festival held in Plum Blossom Hill, the largest plum collection in China, attracts thousands of tourists both domestically and internationally. Other events include Nanjing Baima Peach Blossom and Kite Festival, Jiangxin Zhou Fruit Festival and Linggu Temple Sweet Osmanthus Festival.
  Fact 0.0: Nanjing is a popular tourist destination.
  Fact 0.1: Nanjing hosts a series of government-organised events throughout the year.
  Fact 0.2: The annual International Plum Blossom Festival is held in Plum Blossom Hill.
  Fact 0.3: Plum Blossom Hill has the largest plum collection in China.
  Fact 0.4: The International Plum Blossom Festival attracts thousands of tourists both domestically and internationally.
  Fact 0.5: Other Nanjing events include the Nanjing Baima Peach Blossom and Kite Festival.
  Fact 0.6: Other Nanjing events include the Jiangxin Zhou Fruit Festival.
  Fact 0.7: Other Nanjing events include the Linggu Temple Sweet Osmanthus Festival.
Sentence 1: According to the Sixth China Census, the total population of the City of Nanjing reached 8.005 million in 2010. The statistics in 2011 estimated the total population to be 8.11 million. The birth rate was 8.86 percent and the death rate was 6.88 percent. The urban area had a population of 6.47 million people. The sex ratio of the city population was 107.31 males to 100 females.
  Fact 1.0: According to the Sixth China Census, the total population of the City of Nanjing reached 8.005 million in 2010.
  Fact 1.1: The statistics in 2011 estimated the total population of Nanjing to be 8.11 million.
  Fact 1.2: The birth rate in Nanjing was 8.86 percent.
  Fact 1.3: The death rate in Nanjing was 6.88 percent.
  Fact 1.4: The urban area of Nanjing had a population of 6.47 million people.
  Fact 1.5: The sex ratio of the Nanjing city population was 107.31 males to 100 females.

Retrieved items:
<item 1>
Miami
Tourism is also an important industry in Miami. Along with finance and business, the beaches, conventions, festivals and events draw over 38 million visitors
annually into the city, from across the country and around the world, spending $17.1 billion. The Art Deco District in South Beach, is reputed as one of the
most glamorous in the world for its nightclubs, beaches, historical buildings, and shopping. Annual events such as the Sony Ericsson Open, Art Basel, Winter
Music Conference, South Beach Wine & Food Festival, and Mercedes-Benz Fashion Week Miami attract millions to the metropolis every year.
</item 1>

<item 2>
New York City
The city's population in 2010 was 44% white (33.3% non-Hispanic white), 25.5% black (23% non-Hispanic black), 0.7% Native American, and 12.7% Asian. Hispanics
of any race represented 28.6% of the population, while Asians constituted the fastest-growing segment of the city's population between 2000 and 2010; the
non-Hispanic white population declined 3 percent, the smallest recorded decline in decades; and for the first time since the Civil War, the number of blacks
declined over a decade.
</item 2>

<item 3>
New Haven, Connecticut
The U.S. Census Bureau reports a 2010 population of 129,779, with 47,094 households and 25,854 families within the city of New Haven. The population density is
6,859.8 people per square mile (2,648.6/km²). There are 52,941 housing units at an average density of 2,808.5 per square mile (1,084.4/km²). The racial makeup
of the city is 42.6% White, 35.4% African American, 0.5% Native American, 4.6% Asian, 0.1% Pacific Islander, 12.9% from other races, and 3.9% from two or more
races. Hispanic or Latino residents of any race were 27.4% of the population. Non-Hispanic Whites were 31.8% of the population in 2010, down from 69.6% in 1970.
The city's demography is shifting rapidly: New Haven has always been a city of immigrants and currently the Latino population is growing rapidly.
</item 3>

<item 4>
London
London is one of the leading tourist destinations in the world and in 2015 was ranked as the most visited city in the world with over 65 million visits. It is
also the top city in the world by visitor cross-border spending, estimated at US$20.23 billion in 2015 Tourism is one of London's prime industries, employing
the equivalent of 350,000 full-time workers in 2003, and the city accounts for 54% of all inbound visitor spend in UK. As of 2016 London is rated as the world
top ranked city destination by TripAdvisor users.
</item 4>

<item 5>
Seattle
In recent years, the city has experienced steady population growth, and has been faced with the issue of accommodating more residents. In 2006, after growing by
4,000 citizens per year for the previous 16 years, regional planners expected the population of Seattle to grow by 200,000 people by 2040. However, former mayor
Greg Nickels supported plans that would increase the population by 60%, or 350,000 people, by 2040 and worked on ways to accommodate this growth while keeping
Seattle's single-family housing zoning laws. The Seattle City Council later voted to relax height limits on buildings in the greater part of Downtown, partly
with the aim to increase residential density in the city centre. As a sign of increasing inner-city growth, the downtown population crested to over 60,000 in
2009, up 77% since 1990.
</item 5>

<item 6>
Hotels in Toronto
Hotels in Toronto have been some of the most prominent buildings in the city and the hotel industry is one of the city's most important. The Greater Toronto
Area has 183 hotels with a total of almost 36,000 rooms. In 2010, there were 8.9 million room nights sold. Toronto is a popular tourist destination, with it
having the 6th highest room occupancy rate in North America, but about two thirds of rooms are taken by commercial, government, or convention travellers.
</item 6>

<item 7>
Oklahoma City
As of the 2010 census, there were 579,999 people, 230,233 households, and 144,120 families residing in the city. The population density was 956.4 inhabitants
per square mile (321.9/km²). There were 256,930 housing units at an average density of 375.9 per square mile (145.1/km²).
</item 7>

<item 8>
San Diego
As of the Census of 2010, there were 1,307,402 people living in the city of San Diego. That represents a population increase of just under 7% from the 1,223,400
people, 450,691 households, and 271,315 families reported in 2000. The estimated city population in 2009 was 1,306,300. The population density was 3,771.9
people per square mile (1,456.4/km2). The racial makeup of San Diego was 45.1% White, 6.7% African American, 0.6% Native American, 15.9% Asian (5.9% Filipino,
2.7% Chinese, 2.5% Vietnamese, 1.3% Indian, 1.0% Korean, 0.7% Japanese, 0.4% Laotian, 0.3% Cambodian, 0.1% Thai).
</item 8>

<item 9>
Atlantic City, New Jersey
At the 2010 United States Census, there were 39,558 people, 15,504 households, and 8,558 families residing in the city. The population density was 3,680.8 per
square mile (1,421.2/km2). There were 20,013 housing units at an average density of 1,862.2 per square mile (719.0/km2). The racial makeup of the city was
26.65% (10,543) White, 38.29% (15,148) Black or African American, 0.61% (242) Native American, 15.55% (6,153) Asian, 0.05% (18) Pacific Islander, 14.03% (5,549)
from other races, and 4.82% (1,905) from two or more races. Hispanics or Latinos of any race were 30.45% (12,044) of the population.
</item 9>

<item 10>
Houston
According to the 2010 Census, whites made up 51% of Houston's population; 26% of the total population were non-Hispanic whites. Blacks or African Americans made
up 25% of Houston's population. American Indians made up 0.7% of the population. Asians made up 6% (1.7% Vietnamese, 1.3% Chinese, 1.3% Indian, 0.9% Pakistani,
0.4% Filipino, 0.3% Korean, 0.1% Japanese), while Pacific Islanders made up 0.1%. Individuals from some other race made up 15.2% of the city's population, of
which 0.2% were non-Hispanic. Individuals from two or more races made up 3.3% of the city. At the 2000 Census, there were 1,953,631 people and the population
density was 3,371.7 people per square mile (1,301.8/km²).
</item 10>
=== END ITEM id=2c130e68b326d5a4 ===
