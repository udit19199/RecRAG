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

=== ITEM id=1f9d91999275559e ===
Gold sentences and facts:
Sentence 0: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States. The population was 871 at the 2010 census.
  Fact 0.0: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States.
  Fact 0.1: The population of Cleveland was 871 at the 2010 census.
Sentence 1: ``All by Myself ''is a song by American artist Eric Carmen released in 1975. The verse is based on the second movement (Adagio sostenuto) of Sergei Rachmaninoff's Piano Concerto No. 2 in C minor, Opus 18. The chorus is borrowed from the song`` Let's Pretend'', which Carmen wrote and recorded with the Raspberries in 1972.
  Fact 1.0: 'All by Myself' is a song by American artist Eric Carmen.
  Fact 1.1: 'All by Myself' was released in 1975.
  Fact 1.2: The verse of 'All by Myself' is based on the second movement (Adagio sostenuto) of Sergei Rachmaninoff's Piano Concerto No. 2 in C minor, Opus 18.
  Fact 1.3: The chorus of 'All by Myself' is borrowed from the song 'Let's Pretend'.
  Fact 1.4: Eric Carmen wrote and recorded 'Let's Pretend' with the Raspberries in 1972.
Sentence 2: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina near the Cabarrus County line. It is situated near the Yadkin River and is served by U.S. Highway 52 and Old Beatty Ford Road. Gold was found in this small town outside Salisbury in the 19th century.
  Fact 2.0: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina.
  Fact 2.1: Gold Hill is near the Cabarrus County line.
  Fact 2.2: Gold Hill is situated near the Yadkin River.
  Fact 2.3: Gold Hill is served by U.S. Highway 52.
  Fact 2.4: Gold Hill is served by Old Beatty Ford Road.
  Fact 2.5: Gold was found in Gold Hill, a small town outside Salisbury, in the 19th century.
Sentence 3: The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
  Fact 3.0: The Definitive Collection is a 1997 greatest hits compilation album.
  Fact 3.1: The Definitive Collection is a compilation of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen.
  Fact 3.2: The Definitive Collection features five hits by the Raspberries.
  Fact 3.3: The Raspberries are a power pop group which Eric Carmen led in the early 1970s.
  Fact 3.4: The Definitive Collection contains Eric Carmen's versions of two major hits he wrote for Shaun Cassidy.
  Fact 3.5: The Definitive Collection contains two popular songs from the movie 'Dirty Dancing'.
  Fact 3.6: The Definitive Collection contains Eric Carmen's greatest hit, 'All By Myself'.

Retrieved items:
<item 1>
The Definitive Collection (Eric Carmen album)
The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features
five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun
Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
</item 1>

<item 2>
Hungry Eyes
``Hungry Eyes ''is a song performed by American artist Eric Carmen, a former member of the band Raspberries, and was featured in the film Dirty Dancing (1987).
The song was recorded at Beachwood Studios in Beachwood, Ohio in 1987.`` Hungry Eyes'' peaked at # 4 on the Billboard Hot 100 chart and # 3 on the Cash Box Top
100 in 1988. The power ballad was not released commercially in the UK, but it managed to peak at # 82 in January 1988, having charted purely on import sales.
</item 2>

<item 3>
Never Gonna Fall in Love Again
"Never Gonna Fall in Love Again" is a song co-written and recorded by American pop rock artist Eric Carmen. It was released as the second single from Carmen's
self-titled debut solo album, the song peaked at number 11 on the US "Billboard" Hot 100 chart in June 1976, remaining in the Top 40 for ten weeks. The song
reached number one on the "Billboard" Easy Listening chart. In Canada, it was a number-one hit on both charts.
</item 3>

<item 4>
Change of Heart (Eric Carmen album)
Change of Heart is a 1978 album by Eric Carmen. It was his third solo LP, and reached #137 on the "Billboard" album chart.
</item 4>

<item 5>
Ain't Living Long Like This
Ain't Living Long Like This is the debut studio album by American country music singer-songwriter Rodney Crowell, released in 1978 by Warner Bros. Records. It
failed to enter the Top Country Albums chart. The songs, "Elvira", "Baby Better Start Turnin' 'Em Down" and "(Now and Then, There's) A Fool Such as I" were
released as singles but they all failed to chart within the top 40. Despite this, "Ain't Living Long Like This" is considered one Crowell's best and most
influential albums. Brett Hartenbach of Allmusic says it ""not only showcases his songwriting prowess, but also his ability to deliver a song, whether it's one
of his own or the work of another writer"". Most of the songs on this album were later covered by other artists including The Oak Ridge Boys and Alan Jackson.
When the album was re-released in 2002 the font on the cover was enlarged to make it more legible.
</item 5>

<item 6>
You Belong to Me (1952 song)
The first 1952 recording of the song was by Joni James. She had seen the sheet music in the Woods Building in Chicago and the lyrics attracted her. She recorded
the song in February, 1952, in Chicago and it was released in March on the local Sharp Records label as her second single on August 5, 1952, after Jo Stafford,
Patti Page and Dean Martin had covered it. James' version also was issued on M-G-M Records for national distribution. The best - known early 1952 version of the
song was recorded after James' recording by Sue Thompson on Mercury's country label as catalog number 6407. It was soon covered by Patti Page, whose version was
issued by Mercury as catalog number 5899, with ``I Went to Your Wedding ''(a bigger Patti Page hit, reaching No 1) on the flip side. It entered the Billboard
chart on August 22, 1952, and lasted 12 weeks on the chart, peaking at No. 4.
</item 6>

<item 7>
Take Me Home, Country Roads
``Take Me Home, Country Roads ''One of earliest U.S.
</item 7>

<item 8>
Linndale, Ohio
Linndale is the smallest village in Cuyahoga County, Ohio, United States. It is landlocked, surrounded by the cities of Cleveland and Brooklyn. According to the
2010 census, the village achieved the second highest growth rate in Cuyahoga County: 53% as the population increased from 117 to 179, although the last house
was built in 1968 and there are only 37 residential addresses.
</item 8>

<item 9>
All by Myself
``All by Myself ''is a song by American artist Eric Carmen released in 1975. The verse is based on the second movement (Adagio sostenuto) of Sergei
Rachmaninoff's Piano Concerto No. 2 in C minor, Opus 18. The chorus is borrowed from the song`` Let's Pretend'', which Carmen wrote and recorded with the
Raspberries in 1972.
</item 9>

<item 10>
Take Me Home, Country Roads
vinyl singles Audio sample file help
</item 10>
=== END ITEM id=1f9d91999275559e ===

=== ITEM id=14bcf8a78d35748f ===
Gold sentences and facts:
Sentence 0: The Zone 5 Military Museum (Bao Tang Khu 5) is a military museum located at 3 Duy Tân, Da Nang, Vietnam. It covers all Vietnamese resistance to foreign occupation from the Chinese occupation, the First Indochina War with the French, the Vietnam War and the current standoff with China over the Spratly Islands and the Paracel Islands.
  Fact 0.0: The Zone 5 Military Museum (Bao Tang Khu 5) is a military museum.
  Fact 0.1: The Zone 5 Military Museum is located at 3 Duy Tân, Da Nang, Vietnam.
  Fact 0.2: The museum covers all Vietnamese resistance to foreign occupation from the Chinese occupation.
  Fact 0.3: The museum covers Vietnamese resistance in the First Indochina War with the French.
  Fact 0.4: The museum covers Vietnamese resistance in the Vietnam War.
  Fact 0.5: The museum covers the current standoff with China over the Spratly Islands and the Paracel Islands.
Sentence 1: South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa District), and Spratly Islands (Trường Sa District), are also part of this region.
  Fact 1.0: South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam.
  Fact 1.1: South Central Coast consists of the independent municipality of Đà Nẵng and seven other provinces.
  Fact 1.2: The two southern provinces, Ninh Thuận and Bình Thuận, are sometimes seen as part of the Southeast region.
  Fact 1.3: The Paracel Islands (Hoàng Sa District) are part of South Central Coast.
  Fact 1.4: The Spratly Islands (Trường Sa District) are part of South Central Coast.
Sentence 2: A Lưới is a rural district of Thừa Thiên-Huế Province in the North Central Coast region of Vietnam. It is located west in the highly mountainous area of A Shau Valley bordering Laos. The population includes many Bru, Hoa and Tà Ôi people. As of 2003 the district had a population of 38,616. The district covers an area of 1,229 km² and its capital lies at A Lưới, a former French airfield, later used by the Americans in Operation Delaware and then by the North Vietnamese for courier flights.
  Fact 2.0: A Lưới is a rural district of Thừa Thiên-Huế Province.
  Fact 2.1: A Lưới is in the North Central Coast region of Vietnam.
  Fact 2.2: A Lưới is located west in the highly mountainous area of A Shau Valley.
  Fact 2.3: A Lưới borders Laos.
  Fact 2.4: The population of A Lưới includes many Bru, Hoa and Tà Ôi people.
  Fact 2.5: As of 2003, the A Lưới district had a population of 38,616.
  Fact 2.6: The A Lưới district covers an area of 1,229 km².
  Fact 2.7: The capital of the A Lưới district is at A Lưới.
  Fact 2.8: The capital A Lưới is a former French airfield.
  Fact 2.9: The A Lưới airfield was later used by the Americans in Operation Delaware.
  Fact 2.10: The A Lưới airfield was later used by the North Vietnamese for courier flights.

Retrieved items:
<item 1>
Cả River
The Cả River (Laotian: Nam Khan, Vietnamese: Sông Cả or better known as sông Lam or Lam River wikt:蓝) is a river in mainland Southeast Asia. It originates in
the Loi Mountains of Laos, crossing Laos's Xiangkhouang Province, Vietnam's Nghệ An and Hà Tĩnh provinces and empties into the Gulf of Tonkin, on the North
Central Coast of Vietnam, after a 512 km journey. The Cả River zone is classified as 300 km by the Vietnam Geographical Survey. The Bến Thủy bridge, crossing
into Bến Thủy, Vinh, crosses the Cả River on its Cửa Hội estuary.
</item 1>

<item 2>
South Central Coast
South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven
other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa
District), and Spratly Islands (Trường Sa District), are also part of this region.
</item 2>

<item 3>
A Lưới District
A Lưới is a rural district of Thừa Thiên-Huế Province in the North Central Coast region of Vietnam. It is located west in the highly mountainous area of A Shau
Valley bordering Laos. The population includes many Bru, Hoa and Tà Ôi people. As of 2003 the district had a population of 38,616. The district covers an area
of 1,229 km² and its capital lies at A Lưới, a former French airfield, later used by the Americans in Operation Delaware and then by the North Vietnamese for
courier flights.
</item 3>

<item 4>
Zone 5 Military Museum, Danang
The Zone 5 Military Museum (Bao Tang Khu 5) is a military museum located at 3 Duy Tân, Da Nang, Vietnam. It covers all Vietnamese resistance to foreign
occupation from the Chinese occupation, the First Indochina War with the French, the Vietnam War and the current standoff with China over the Spratly Islands
and the Paracel Islands.
</item 4>

<item 5>
Lâm Đồng Province
Lâm Đồng () is a province located in the Central Highlands () region of Vietnam. Its capital is Da Lat. Lâm Đồng borders Khánh Hòa Province and Ninh Thuận
Province to the east, Đồng Nai Province to the southwest, Bình Thuận Province to the southeast, Đắk Lắk Province to the north, and Đắk Nông Province to the
northwest. It is the only Central Highlands province which does not share its western border with Cambodia.
</item 5>

<item 6>
Kon Tum Province
Kon Tum Province lies in the Central Highlands region of Vietnam and shares borders with Laos and Cambodia. It has an area of 9,934 square km and a population
of approximately 530,000. The economy is primarily agricultural.
</item 6>

<item 7>
Nanjing
The area around Nanjing is called Hsiajiang (下江, Downstream River) region, with Jianghuai (江淮) stressing northern part and Jiangzhe (江浙) stressing southern
part. The region is also known as Dongnan (東南, South East, the Southeast) and Jiangnan (江南, River South, south of Yangtze).
</item 7>

<item 8>
Northeast (Vietnam)
The northern part junction with Vietnam-China border are the plateau (highland) turns from west to east are: Bắc Hà, Quản Bạ, Đồng Văn. Two first plateau has an
average elevation of 1000-1200m. Đồng Văn Plateau is 1600m. River and stream flowing through the plateau created a long and deep canyons. There are also some
small plain, which is Thất Khê, Lạng Sơn, Lộc Bình, Cao Bằng.
</item 8>

<item 9>
History of Vietnam
In 207 BC, Qin warlord Triệu Đà (pinyin: Zhao Tuo) established his own independent kingdom in present - day Guangdong / Guangxi area. He proclaimed his new
kingdom as Nam Việt (pinyin: Nanyue), starting the Triệu dynasty. Triệu Đà later appointed himself a commandant of central Guangdong, closing the borders and
conquering neighboring districts and titled himself ``King of Nam Viet ''In 179 BC, he defeated King An Dương Vương and annexed Âu Lạc.
</item 9>

<item 10>
Ban Nampo
Ban Nampo is a village in Vientiane Province, Laos. It is located north along Route 13 from Vang Vieng, not far from the eastern bank of the Nam Song River. The
Nam Po River flows into the Nam Song to the south. To the north is the village of Pak Pok.
</item 10>
=== END ITEM id=14bcf8a78d35748f ===

=== ITEM id=0c302971d87ff156 ===
Gold sentences and facts:
Sentence 0: Herodes Atticus with his wife, the Roman Aristocrat Aspasia Annia Regilla, had erected a great outdoor nymphaeum (a monumental fountain) at Olympia, Greece. The monumental fountain features statues and honors members of the ruling imperial family, relatives of Herodes Atticus and his wife. Among the statues is a statue of Vibullia. The statue bust of Vibullia is on display at the Archaeological Museum of Olympia.
  Fact 0.0: Herodes Atticus and his wife, the Roman aristocrat Aspasia Annia Regilla, erected a great outdoor nymphaeum (a monumental fountain) at Olympia, Greece.
  Fact 0.1: The monumental fountain features statues.
  Fact 0.2: The monumental fountain honors members of the ruling imperial family.
  Fact 0.3: The monumental fountain honors relatives of Herodes Atticus and his wife.
  Fact 0.4: Among the statues is a statue of Vibullia.
  Fact 0.5: The statue bust of Vibullia is on display at the Archaeological Museum of Olympia.
Sentence 1: Herodes Atticus (, "Hērōidēs ho Attikos"; 177), or Atticus Herodes, was a distinguished and rich Greek aristocrat and sophist who served as a Roman senator. Appointed consul at Rome in 143, he was the first Greek to hold the rank of "consul ordinarius", as opposed to "consul suffectus". In Latin, his full name was given as Lucius Vibullius Hipparchus Tiberius Claudius Atticus Herodes (). According to Philostratus, Herodes Atticus was a notable proponent of the Second Sophistic. M.I. Finley described Herodes Atticus as "patron of the arts and letters (and himself a writer and scholar of importance), public benefactor on an imperial scale, not only in Athens but elsewhere in Greece and Asia Minor, holder of many important posts, friend and kinsman of emperors."
  Fact 1.0: Herodes Atticus (177) was a distinguished and rich Greek aristocrat and sophist.
  Fact 1.1: Herodes Atticus was a Roman senator.
  Fact 1.2: Herodes Atticus was appointed consul at Rome in 143.
  Fact 1.3: Herodes Atticus was the first Greek to hold the rank of 'consul ordinarius', as opposed to 'consul suffectus'.
  Fact 1.4: In Latin, Herodes Atticus's full name was given as Lucius Vibullius Hipparchus Tiberius Claudius Atticus Herodes.
  Fact 1.5: According to Philostratus, Herodes Atticus was a notable proponent of the Second Sophistic.
  Fact 1.6: M.I. Finley described Herodes Atticus as 'patron of the arts and letters (and himself a writer and scholar of importance), public benefactor on an imperial scale, not only in Athens but elsewhere in Greece and Asia Minor, holder of many important posts, friend and kinsman of emperors.'

Retrieved items:
<item 1>
Religion in ancient Rome
In the wake of religious riots in Egypt, the emperor Decius decreed that all subjects of the Empire must actively seek to benefit the state through witnessed
and certified sacrifice to "ancestral gods" or suffer a penalty: only Jews were exempt. Decius' edict appealed to whatever common mos maiores might reunite a
politically and socially fractured Empire and its multitude of cults; no ancestral gods were specified by name. The fulfillment of sacrificial obligation by
loyal subjects would define them and their gods as Roman. Roman oaths of loyalty were traditionally collective; the Decian oath has been interpreted as a design
to root out individual subversives and suppress their cults, but apostasy was sought, rather than capital punishment. A year after its due deadline, the edict
expired.
</item 1>

<item 2>
Julia Livilla
Julia Livilla was the youngest great-granddaughter of Emperor Augustus, great-niece and adoptive granddaughter of the Emperor Tiberius, sister of the Emperor
Caligula, niece of the Emperor Claudius, and through her eldest sister Agrippina the Younger, maternal aunt of the Emperor Nero. In most ancient literary
sources, on inscriptions and on coins, she is simply called "Julia". It is possible that she dropped the use of her cognomen after the "damnatio memoriae" of
her paternal aunt Livilla (sister of Germanicus and Claudius) after whom she was named. However, on her sepulchral inscription, she is explicitly named
"Livilla, daughter of Germanicus", which suggests that in her time she was called either "Julia" or "Livilla".
</item 2>

<item 3>
Johann Grabbe
A child prodigy, he became a member of the Bückeburg Court choir at 11, learned the organ from Cornelius Conradus, succeeded him as organist, and was then, like
Heinrich Schütz, awarded a scholarship to study with Giovanni Gabrieli in Venice. While there, Grabbe published his "Primo libro" of madrigals as his graduation
thesis.
</item 3>

<item 4>
Julia the Younger
Julia the Younger was not a member of the Julian gens by birth: being the daughter of Marcus Vipsanius Agrippa made her a "Vipsania Agrippina" by birth,
although there are no contemporary sources that show that that name was ever used for her. She came to belong to the household of the Julio-Claudian dynasty as
she was raised and instructed by her maternal grandfather Augustus. Further, Augustus adopted Tiberius as his son (and heir), while Tiberius was remarried to
Julia the Elder. Augustus became something of a "paternal" grandfather to Julia the Elder's children, too, including Julia the Younger. A "formal" adoption "in
the family of the Caesars" among the offspring of Agrippa and Julia the Elder is however only recorded regarding Vipsania Julia's brothers Gaius Vipsanius
Agrippa—hence Gaius Julius Caesar—and Lucius Vipsanius Agrippa—hence Lucius Julius Caesar.
</item 4>

<item 5>
Dalit Buddhist movement
The Dalit Buddhist movement (also known as Neo-Buddhist movement) is a socio - political movement by Dalits in India started by B.R. Ambedkar. It radically
re-interpreted Buddhism and created a new school of Buddhism called Navayana. The movement has sought to be a socially and politically engaged form of Buddhism.
</item 5>

<item 6>
Livia Millhagen
Millhagen was born in Stockholm and studied at Malmö Theatre Academy 1995–99. In 1997 she appeared at the Royal Dramatic Theatre in August Strindberg's
"Fadren", directed by Staffan Valdemar Holm, and she is a regular cast member at that theatre.
</item 6>

<item 7>
Manon Gropius
Alma Manon Gropius (October 5, 1916 – April 22, 1935) was the daughter of the architect Walter Gropius and the composer and diarist Alma Mahler and the
stepdaughter of the novelist and poet Franz Werfel. She is a "Randfigur" (peripheral person) whose importance lies in her key relationships to major figures: a
muse who inspired the composer Alban Berg as well as Werfel and the Nobel Prize-winning writer Elias Canetti. Manon Gropius is most often cited as the "angel"
and dedicatee of Berg's Violin Concerto (1935).
</item 7>

<item 8>
Velma Barfield
Velma Barfield was born in rural South Carolina, but was raised near Fayetteville, North Carolina. Barfield's father reportedly was physically abusive and her
mother, Lillian Bullard, did not intervene. She escaped by marrying Thomas Burke in 1949. The couple had two children and were reportedly happy until Barfield
had a hysterectomy and developed back pain. These events led to a behavioral change in Barfield and an eventual drug addiction.
</item 8>

<item 9>
Grace Fernald
Grace Maxwell Fernald (November 29, 1879 – January 16, 1950) was an educational psychologist and influential figure in early twentieth century literacy
education. Fernald established "the first clinic for remedial instruction in 1921 at the University of California, Los Angeles". Tracing tactile learning
tendencies back to Quintilian, Séguin, and Montessori, Fernald's kinesthetic spelling and reading method prompted struggling students to trace words. Years of
research culminated in 1943 with her classic work, "Remedial Techniques in Basic School Subjects". The popular kinesthetic method anchors modern instruction in
the areas of special education and remedial reading. Kinesthetic learning is also included as one of Howard Gardner's multiple intelligences. Fernald's notion
of incorporating the physical with the auditory, verbal, and visual elements of reading instruction, now known as "VAKT", multimodal learning, or multisensory
imagery, continues to guide educators today.
</item 9>

<item 10>
La Silvia
La Silvia (RV 734) is an "dramma pastorale per musica" in three acts by Antonio Vivaldi to an Italian libretto by Enrico Bissari. It was first performed on 28
August 1721 at the Teatro Regio Ducale in Milan on the occasion of the birthday celebrations of the Austrian Empress Elisabeth Christine, wife of Emperor
Charles VI of Austria.
</item 10>

<item 11>
Sigrid Brahe
Sigrid Brahe was the daughter of count Per Brahe the Elder and Beata Stenbock and niece of queen dowager Catherine Stenbock, and sister of Erik Brahe
(1552–1614), Gustaf Brahe (1558–1615), Margareta Brahe (1559–1638), Magnus Brahe (1564–1633) and Abraham Brahe (1569–1630). After the death of queen Catherine
Jagiellon in 1583, king John III of Sweden had plans to marry her, but gave up the plan in consideration for the opposition of his siblings and instead married
Gunilla Bielke in 1585. Instead, her family engaged her to count Erik Bielke af Åkerö upon the wish of the family and queen Gunilla Bielke. The engagement was
made against the will of Sigrid Brahe, who was in love with baron Johan Nilsson Gyllenstierna.
</item 11>

<item 12>
Self-Strengthening Movement
The Self-Strengthening Movement (), also known as the Westernization or Western Affairs Movement () or Tongzhi Reforms (), c. 1861 – 1895, was a period of
institutional reforms initiated in China during the late Qing dynasty following the military disasters of the Opium Wars against the British Empire and the vast
internal devastation of the Taiping and other concurrent rebellions.
</item 12>

<item 13>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 13>

<item 14>
Edward Alacampe
Edward Alacampe (1581 – 6 February 1646), an English Jesuit, became a member of the English College, Rome in 1605. Three years later he entered the Society of
Jesus; in 1614, he was at the new college in Liege. Afterwards, he held the office of procurator at Rome, and died in the house of probation at Ghent.
</item 14>

<item 15>
Roman Republic
The Hortensian Law deprived the patricians of their last weapon against the plebeians, and thus resolved the last great political question of the era. No such
important political changes occurred between 287 BC and 133 BC. The important laws of this era were still enacted by the senate. In effect, the plebeians were
satisfied with the possession of power, but did not care to use it. The senate was supreme during this era because the era was dominated by questions of foreign
and military policy. This was the most militarily active era of the Roman Republic.
</item 15>

<item 16>
Queen Victoria
Victoria married her first cousin, Prince Albert of Saxe-Coburg and Gotha, in 1840. Their nine children married into royal and noble families across the
continent, tying them together and earning her the sobriquet "the grandmother of Europe". After Albert's death in 1861, Victoria plunged into deep mourning and
avoided public appearances. As a result of her seclusion, republicanism temporarily gained strength, but in the latter half of her reign her popularity
recovered. Her Golden and Diamond Jubilees were times of public celebration.
</item 16>

<item 17>
John, King of England
Henry II wanted to secure the southern borders of Aquitaine and decided to betroth his youngest son to Alais, the daughter and heiress of Humbert III of Savoy.
As part of this agreement John was promised the future inheritance of Savoy, Piedmont, Maurienne, and the other possessions of Count Humbert. For his part in
the potential marriage alliance, Henry II transferred the castles of Chinon, Loudun and Mirebeau into John's name; as John was only five years old his father
would continue to control them for practical purposes. Henry the Young King was unimpressed by this; although he had yet to be granted control of any castles in
his new kingdom, these were effectively his future property and had been given away without consultation. Alais made the trip over the Alps and joined Henry
II's court, but she died before marrying John, which left the prince once again without an inheritance.
</item 17>

<item 18>
Bhoodan movement
The Bhoodan Movement or $6 - Land Gift Movement, was a voluntary land reform movement in India, started by Acharya Vinoba Bhave in 1951 at Pochampally village
in Telangana which is now known as Bhoodan Pochampally.
</item 18>

<item 19>
Herodes Atticus
Herodes Atticus (, "Hērōidēs ho Attikos"; 177), or Atticus Herodes, was a distinguished and rich Greek aristocrat and sophist who served as a Roman senator.
Appointed consul at Rome in 143, he was the first Greek to hold the rank of "consul ordinarius", as opposed to "consul suffectus". In Latin, his full name was
given as Lucius Vibullius Hipparchus Tiberius Claudius Atticus Herodes (). According to Philostratus, Herodes Atticus was a notable proponent of the Second
Sophistic. M.I. Finley described Herodes Atticus as "patron of the arts and letters (and himself a writer and scholar of importance), public benefactor on an
imperial scale, not only in Athens but elsewhere in Greece and Asia Minor, holder of many important posts, friend and kinsman of emperors."
</item 19>

<item 20>
Virgil
In the Middle Ages, Virgil's reputation was such that it inspired legends associating him with magic and prophecy. From at least the 3rd century, Christian
thinkers interpreted Eclogues 4, which describes the birth of a boy ushering in a golden age, as a prediction of Jesus' birth. As such, Virgil came to be seen
on a similar level as the Hebrew prophets of the Bible as one who had heralded Christianity.
</item 20>

<item 21>
Peter Agricola
Peter Agricola (June 29, 1525 – July 5 or 7, 1585) was a German Renaissance humanist, educator, classical scholar and theologian, diplomat and statesman,
disciple of Martin Luther, friend and collaborator of Philipp Melanchthon.
</item 21>

<item 22>
Ashur-nirari V
Ashur-nirari V was a son of Adad-nirari III, and preceded by his brother, Ashur-dan III. He inherited a difficult situation from his predecessor. The Assyrian
rulership was severely limited by the influence of court dignitaries, particularly that of Shamshi-ilu, who was the commander-in-chief (turtanu). According to
the eponym canon, for four years the king was compelled to stay "in the land." It was customary for the Assyrian king to campaign every year, and such an
indication usually meant the kingship had been seriously weakened. In his fourth and fifth regnal years, however, he campaigned to Namri (Namar). In 746 BC, a
revolt broke out again, and in the following year the throne was seized by Tiglath-Pileser III, who may have been his brother or his son, or, alternatively, a
usurper with no relationship to the previous royal house at all.
</item 22>

<item 23>
Vibullia Alcia Agrippina
Herodes Atticus with his wife, the Roman Aristocrat Aspasia Annia Regilla, had erected a great outdoor nymphaeum (a monumental fountain) at Olympia, Greece. The
monumental fountain features statues and honors members of the ruling imperial family, relatives of Herodes Atticus and his wife. Among the statues is a statue
of Vibullia. The statue bust of Vibullia is on display at the Archaeological Museum of Olympia.
</item 23>

<item 24>
Julia the Younger
Her younger sister Agrippina the Elder and youngest full brother, Marcus Vipsanius Agrippa Postumus, were named after their natural father only until Agrippa
Postumus was adopted by Augustus as "Marcus Julius Caesar Agrippa Postumus". Likewise, her eldest half-sisters, Vipsania Agrippina and Vipsania Marcella, were
named after their father. Her younger half-brother, unnamed in contemporary sources, was later sometimes dubbed "Tiberillus," after his father Tiberius, and
died young.
</item 24>

<item 25>
Giovanni Battista Caviglia
Giovanni Battista Caviglia (1770 in Genoa – September 7, 1845 in Paris) was an explorer, navigator and Italian Egyptologist. He was one of the pioneers of
Egyptian archeology of his time. He was influential in the excavation of the Sphinx of Giza near Cairo.
</item 25>

<item 26>
Alice Clere
Alice Clere (died 1538) was the daughter of Sir William Boleyn and his wife Margaret Ormond (otherwise Butler), the daughter and co-heiress of Thomas Butler,
7th Earl of Ormond. Alice was thus the sister of Thomas Boleyn, 1st Earl of Wiltshire, and the aunt of King Henry VIII's second Queen, Anne Boleyn.
</item 26>

<item 27>
Grimaldo Canella
Grimaldo Canella (d. c. 1184) was the youngest son of Otto Canella and Consul of Genoa in 1162, 1170, and 1184. He later served as an ambassador to the Holy
Roman Empire of Frederick Barbarossa.
</item 27>

<item 28>
Pyrrhic victory
"Pyrrhic victory" is named after King Pyrrhus of Epirus, whose army suffered irreplaceable casualties in defeating the Romans at the Battle of Heraclea in 280
BC and the Battle of Asculum in 279 BC, during the Pyrrhic War. After the latter battle, Plutarch relates in a report by Dionysius:
</item 28>

<item 29>
Abul-Abbas
Abul-Abbas was an Asian elephant given to Carolingian emperor Charlemagne by the Abbasid caliph Harun al-Rashid. The elephant's name and events from his life
are recorded in the Carolingian "Annales regni Francorum," and he is mentioned in Einhard's "Vita Karoli Magni". However, no references to the gift or to
interactions with Charlemagne have been found in Abbasid records.
</item 29>

<item 30>
Roman Republic
The first Roman republican wars were wars of both expansion and defence, aimed at protecting Rome itself from neighbouring cities and nations and establishing
its territory in the region. Initially, Rome's immediate neighbours were either Latin towns and villages, or else tribal Sabines from the Apennine hills beyond.
One by one Rome defeated both the persistent Sabines and the local cities, both those under Etruscan control and those that had cast off their Etruscan rulers.
Rome defeated Latin cities in the Battle of Lake Regillus in 496 BC, the Battle of Mons Algidus in 458 BC, the Battle of Corbione in 446 BC, the Battle of
Aricia, and especially the Battle of the Cremera in 477 BC wherein it fought against the most important Etruscan city of Veii.
</item 30>

<item 31>
Humanism
This early group was democratically organised, with male and female members participating in the election of the leadership and promoted knowledge of the
sciences, philosophy, and the arts. The Ethical Culture movement was founded in 1876. The movement's founder, Felix Adler, a former member of the Free Religious
Association, conceived of Ethical Culture as a new religion that would retain the ethical message at the heart of all religions. Ethical Culture was religious
in the sense of playing a defining role in people's lives and addressing issues of ultimate concern.
</item 31>

<item 32>
Palermo
As the Roman Empire was falling apart, Palermo fell under the control of several Germanic tribes. The first were the Vandals in 440 AD under the rule of their
king Geiseric. The Vandals had occupied all the Roman provinces in North Africa by 455 establishing themselves as a significant force. They acquired Corsica,
Sardinia and Sicily shortly afterwards. However, they soon lost these newly acquired possessions to the Ostrogoths. The Ostrogothic conquest under Theodoric the
Great began in 488; Theodoric supported Roman culture and government unlike the Germanic Goths. The Gothic War took place between the Ostrogoths and the Eastern
Roman Empire, also known as the Byzantine Empire. Sicily was the first part of Italy to be taken under control of General Belisarius who was commissioned by
Eastern Emperor. Justinian I solidified his rule in the following years.
</item 32>

<item 33>
Queen Victoria
In 1853, Victoria gave birth to her eighth child, Leopold, with the aid of the new anaesthetic, chloroform. Victoria was so impressed by the relief it gave from
the pain of childbirth that she used it again in 1857 at the birth of her ninth and final child, Beatrice, despite opposition from members of the clergy, who
considered it against biblical teaching, and members of the medical profession, who thought it dangerous. Victoria may have suffered from post-natal depression
after many of her pregnancies. Letters from Albert to Victoria intermittently complain of her loss of self-control. For example, about a month after Leopold's
birth Albert complained in a letter to Victoria about her "continuance of hysterics" over a "miserable trifle".
</item 33>

<item 34>
Gallia Belgica
Provincia Belgica Province of the Roman Empire 22 BC -- 5th century Capital Durocortorum (modern Reims) Augusta Treverorum (modern Trier) Historical era
Antiquity Established after the Gallic Wars 22 BC Ended with Frankish Kingdoms 5th century Today part of Belgium France Luxembourg Germany < 90 Netherlands < 90
</item 34>

<item 35>
Galicia (Spain)
The Roman legions first entered the area under Decimus Junius Brutus in 137–136 BC, but the country was only incorporated into the Roman Empire by the time of
Augustus (29 BC – 19 BC). The Romans were interested in Galicia mainly for its mineral resources, most notably gold. Under Roman rule, most Galician hillforts
began to be – sometimes forcibly – abandoned, and Gallaeci served frequently in the Roman army as auxiliary troops. Romans brought new technologies, new travel
routes, new forms of organizing property, and a new language; latin. The Roman Empire established its control over Galicia through camps (castra) as Aquis
Querquennis, Ciadella camp or Lucus Augusti (Lugo), roads (viae) and monuments as the lighthouse known as Tower of Hercules, in Corunna, but the remoteness and
lesser interest of the country since the 2nd century of our era, when the gold mines stopped being productive, led to a lesser degree of Romanization.
</item 35>

<item 36>
Ebba Stenbock
Ebba Stenbock was the daughter of riksråd and Brita Eriksdotter Leijonhufvud, and the sister of Queen Catherine Stenbock. She was the niece of Queen Margareta
Leijonhufvud, and thereby the cousin of the royal children of that marriage, including the future John III of Sweden and Charles IX of Sweden. In 1573, she
married Clas Eriksson Fleming in the house of her sister, the Queen Dowager in Stockholm, and moved with him to Finland. She had three children during her
marriage: the daughters Katarina, Hebla and Margareta, and her son Johan Fleming. In 1594, her spouse was appointed Governor-General of Finland.
</item 36>

<item 37>
Balbi Holy Conversation
Balbi Holy Conversation (, also known as Titian Madonna and Child with Sts Catherine and Dominic and a Donor) is an oil painting by the Italian late Renaissance
painter Titian, dated to around 1513, and now held at the Fondazione Magnani-Rocca in Traversetolo, near Parma, northern Italy.
</item 37>

<item 38>
Carantania
In 828, Carantania finally became a margraviate of the Carolingian Empire. The local princes were deposed for following the anti-Frankish rebellion of the Lower
Pannonian prince Ljudevit Posavski and replaced by a Germanic (primarily Bavarian) ascendancy. By the 843 Treaty of Verdun, it passed into the hands of Louis
the German (804–876) who, according to the "Annales Fuldenses" (863), gave the title of a "prefect of the Carantanians" ("praelatus Carantanis") to his eldest
son Carloman. In 887 Arnulf of Carinthia (850–899), a grandson of Louis the German, assumed his title of King of the East Franks and became the first Duke of
Carinthia.
</item 38>

<item 39>
Mildgyth
Saint Mildgyth (or Mildgytha) () (died 676) was the youngest daughter of Merewalh, king of Mercia and Saint Eormenburh. She was the youngest sister of Saint
Mildburh of Wenlock and Saint Mildrith. The three sisters have been likened to the three theological virtues: Mildburh to faith, Mildgyth to hope, and Mildrith
to charity.
</item 39>

<item 40>
Lucilla Andrews
Lucilla Matthew Andrews Crichton (born 20 November 1919 in Suez, Egypt – d. 3 October 2006 in Edinburgh, Scotland) was a British writer of 33 romance novels
from 1954 to 1996, she signed as Lucilla Andrews specialised in hospital romances, and under the pen names Diana Gordon and Joanna Marcus published her first
mystery romances.
</item 40>

<item 41>
Emmi Pikler
Pikler's third teacher was her own husband, a mathematician and educator through whose experiences she was confirmed in its development physiological
considerations. They decided together, at the birth of her first child, to allow the child freedom of movement and to await her development patiently. At first
they lived in Trieste and later in Budapest. In 1935 Pikler qualified as a pediatrician in Hungary. Their goal was to promote the healthy development of the
child. From the experience with her daughter, she knew that a child must not be stimulated to movement and to games and that every detail in dealing with the
child and their environment is important. Pikler wrote and gave lectures about the care and upbringing of infants and young children. She published her first
book for parents in 1940 and it went through several editions in Hungary and other countries. The ten years that she worked as a family doctor were difficult
for them not only because the family was Jewish, but also because her husband was in prison for political reasons from 1936 to 1945. With the help of the
parents of the children she cared for, she and her family survived the persecution of Jews during World War II.
</item 41>

<item 42>
Balbina of Rome
Saint Balbina (), sometimes called Balbina of Rome and Balbina the Virgin is venerated as a virgin martyr and saint of the Roman Catholic Church.
</item 42>

<item 43>
Queen Victoria
At the start of her reign Victoria was popular, but her reputation suffered in an 1839 court intrigue when one of her mother's ladies-in-waiting, Lady Flora
Hastings, developed an abdominal growth that was widely rumoured to be an out-of-wedlock pregnancy by Sir John Conroy. Victoria believed the rumours. She hated
Conroy, and despised "that odious Lady Flora", because she had conspired with Conroy and the Duchess of Kent in the Kensington System. At first, Lady Flora
refused to submit to a naked medical examination, until in mid-February she eventually agreed, and was found to be a virgin. Conroy, the Hastings family and the
opposition Tories organised a press campaign implicating the Queen in the spreading of false rumours about Lady Flora. When Lady Flora died in July, the
post-mortem revealed a large tumour on her liver that had distended her abdomen. At public appearances, Victoria was hissed and jeered as "Mrs. Melbourne".
</item 43>

<item 44>
Vipsania Marcella
Vipsania Marcella Agrippina or Marcellina or Vipsania Tertia (born 27 BC or later) was perhaps the only daughter of Roman statesman Marcus Vipsanius Agrippa by
his second wife Claudia Marcella Major. If so, she was the first grandchild to Octavia Minor and first great-niece to Roman Emperor Augustus. If she truly had
the name Marcella, there is no way that she was a daughter of Agrippa's first wife, Caecilia Attica. She and her elder sister Vipsania Agrippina were married
off to Quintus Haterius (cos. 5 BC), Publius Quinctilius Varus (cos. 13 BC) and Tiberius (also cos. 13 BC) respectively. Cornelius Nepos "Att". 19 records the
birth of Tiberius's future wife before the death of Atticus. She and Haterius had a son, Q. Haterius Agrippa, who was consul in AD 22 at a youthful age
(probably the legal minimum of age 33 with a ten-year dispensation as a grandson of Agrippa).
</item 44>

<item 45>
Alboin
However, the "Prosopography of the Later Roman Empire" interprets events and sources differently, believing that Alboin married Chlothsind when already a king
in or shortly before 561, the year of Chlothar's death.
</item 45>

<item 46>
Pope Paul VI
Upon his election to the papacy, Montini took the pontifical name Paul VI (the first to take the name "Paul" since 1605) to indicate a renewed worldwide mission
to spread the message of Christ, following the example of Apostle St. Paul.[citation needed] He re-convened the Second Vatican Council, which was automatically
closed with the death of John XXIII, and gave it priority and direction. After the council had concluded its work, Paul VI took charge of the interpretation and
implementation of its mandates, often walking a thin line between the conflicting expectations of various groups within Catholicism. The magnitude and depth of
the reforms affecting all fields of Church life during his pontificate exceeded similar reform policies of his predecessors and successors. Paul VI was a Marian
devotee, speaking repeatedly to Marian congresses and mariological meetings, visiting Marian shrines and issuing three Marian encyclicals. Following his famous
predecessor Saint Ambrose of Milan, he named Mary as the Mother of the Church during the Second Vatican Council. Paul VI sought dialogue with the world, with
other Christians, other religions, and atheists, excluding nobody.
</item 46>

<item 47>
Mildrith
Mildrith was the daughter of King Merewalh of Magonsaete, a sub-kingdom of Mercia, and Domne Eafe (also sometimes named as Saint Eormenburga), herself the great
granddaughter of King Æthelberht of Kent, and as such appearing in the so-called Kentish Royal Legend.
</item 47>

<item 48>
Religion in ancient Rome
Livy presents these as signs of widespread failure in Roman religio. The major prodigies included the spontaneous combustion of weapons, the apparent shrinking
of the sun's disc, two moons in a daylit sky, a cosmic battle between sun and moon, a rain of red-hot stones, a bloody sweat on statues, and blood in fountains
and on ears of corn: all were expiated by sacrifice of "greater victims". The minor prodigies were less warlike but equally unnatural; sheep become goats, a hen
become a cock (and vice versa) – these were expiated with "lesser victims". The discovery of an androgynous four-year-old child was expiated by its drowning and
the holy procession of 27 virgins to the temple of Juno Regina, singing a hymn to avert disaster: a lightning strike during the hymn rehearsals required further
expiation. Religious restitution is proved only by Rome's victory.
</item 48>

<item 49>
Aleran
Aleran was the Count of Barcelona from 848 to 852. He was also Count of Empúries and Roussillon and Margrave of Septimania together with Isembart from 849 or
850 to 852.
</item 49>

<item 50>
Albi Cathedral
The Cathedral Basilica of Saint Cecilia (French: "Basilique Cathédrale Sainte-Cécile d'Albi"), also known as Albi Cathedral, is the most important Catholic
building in Albi, France and is the seat of the Catholic Archbishop of Albi. First built as a fortress in the aftermath of the Albigensian Crusade; begun in
1282 and under construction for 200 years, it is claimed to be the largest brick building in the world.
</item 50>

<item 51>
Rhine
The Romans kept eight legions in five bases along the Rhine. The actual number of legions present at any base or in all, depended on whether a state or threat
of war existed. Between about AD 14 and 180, the assignment of legions was as follows: for the army of Germania Inferior, two legions at Vetera (Xanten), I
Germanica and XX Valeria (Pannonian troops); two legions at oppidum Ubiorum ("town of the Ubii"), which was renamed to Colonia Agrippina, descending to Cologne,
V Alaudae, a Celtic legion recruited from Gallia Narbonensis and XXI, possibly a Galatian legion from the other side of the empire.
</item 51>

<item 52>
Childebrand I
Childebrand I (678, Heristal - 751) was a Frankish duke ("dux"), son of Pepin of Heristal and Alpaida, brother of Charles Martel. He married Emma of Austrasia
and was given Burgundy by his father. He distinguished himself in the expulsion of the Saracens from France.
</item 52>

<item 53>
Annunziata
Annunziata is the Italian word for (feminine) Annunciation. It is generally understood to refer to the Virgin Mary, receiving the word of the Angel Gabriel that
she is to bear the Christ child; that is, the Virgin Mary after the Annunciation. It is a common theme for iconic reverence in Roman Catholicism (see Immaculate
Conception).
</item 53>

<item 54>
Athanasius of Alexandria
Conflict with Arius and Arianism as well as successive Roman emperors shaped Athanasius's career. In 325, at the age of 27, Athanasius began his leading role
against the Arians as his bishop's assistant during the First Council of Nicaea. Roman emperor Constantine the Great had convened the council in May–August 325
to address the Arian position that the Son of God, Jesus of Nazareth, is of a distinct substance from the Father. Three years after that council, Athanasius
succeeded his mentor as archbishop of Alexandria. In addition to the conflict with the Arians (including powerful and influential Arian churchmen led by
Eusebius of Nicomedia), he struggled against the Emperors Constantine, Constantius II, Julian the Apostate and Valens. He was known as "Athanasius Contra
Mundum" (Latin for Athanasius Against the World).
</item 54>

<item 55>
Deaf education
John Bulwer, an English physician, wrote five works on bodily human communication (particularly gestures). He was the first person in England to propose
educating deaf people, outlining plans for an academy in Philocophus and The Dumbe mans academie.
</item 55>

<item 56>
Gaius Julius Priscus
Priscus was born in the Roman province of Syria, possibly in Damascus, son of a Julius Marinus a local Roman citizen, possibly of some importance. The name of
his mother is unknown, but his brother was Marcus Julius Philippus, later the Roman Emperor known as "Philip the Arab".
</item 56>

<item 57>
Consort Yujiulü
Consort Yujiulü (郁久閭椒房, personal name unknown) (died 452), formally Empress Gong (恭皇后, literally "the respectful empress"), was a consort of Tuoba Huang (Crown
Prince Jingmu), a crown prince of the Chinese/Xianbei dynasty Northern Wei. She was the mother of Emperor Wencheng.
</item 57>

<item 58>
Švitrigaila
Švitrigaila was born to Algirdas, Grand Duke of Lithuania, and his second wife Uliana of Tver. His date of birth is unknown, but it is believed that he was the
youngest or second youngest son of Algirdas. He first appeared in politics in October 1382 when he witnessed the Treaty of Dubysa between his elder brother
Jogaila and the Teutonic Knights. Historians believe that would indicate that at the time Švitrigaila was no younger than 12 which would put his date of birth
sometime before 1370. In a complaint submitted to the Council of Florence, Švitrigaila claimed that he and Jogaila were favorite sons of Algirdas. Before his
death in 1377, Algirdas transferred his throne to Jogaila but made him swear to make Švitrigaila his heir. Jogaila's representatives did not outright deny the
arrangement and instead claimed that it had been modified by mutual agreement between the brothers.
</item 58>

<item 59>
Rotrude
Rotrude (or sometimes referred to as Hruodrud/Hruodhaid) (775/778 – 6 June 810) was a Frankish princess, the second daughter of Charlemagne from his marriage to
Hildegard.
</item 59>

<item 60>
Heresy
Constantine the Great, who along with Licinius had decreed toleration of Christianity in the Roman Empire by what is commonly called the "Edict of Milan", and
was the first Roman Emperor baptized, set precedents for later policy. By Roman law the Emperor was Pontifex Maximus, the high priest of the College of Pontiffs
(Collegium Pontificum) of all recognized religions in ancient Rome. To put an end to the doctrinal debate initiated by Arius, Constantine called the first of
what would afterwards be called the ecumenical councils and then enforced orthodoxy by Imperial authority.
</item 60>

<item 61>
Susan Paul
Susan Paul (1809–1841) was an African-American abolitionist from Boston, Massachusetts. A primary school teacher and member of the Boston Female Anti-Slavery
Society, Paul also wrote the first biography of an African American published in the United States. The book, "Memoir of James Jackson", was published in 1835.
</item 61>

<item 62>
Paul Vigouroux
Paul Vigouroux (1919–1980), also known as Mathieu Laurier, was a French political activist and anti-communist. He was a member of the Jeunesses Patriotes, La
Cagoule, and was secretary general of the Parti français national-collectiviste (PFNC), a political party that was one of the forerunners of the Legion of
French Volunteers Against Bolshevism.
</item 62>

<item 63>
Alyvia Alyn Lind
Alyvia Alyn Lind is an American child actress. She is best known for roles of Faith Newman on the CBS daytime soap opera The Young and the Restless since 2011,
and young 9 - year - old Dolly Parton in the made - for - television movies Dolly Parton's Coat of Many Colors and Christmas of Many Colors: Circle of Love.
</item 63>

<item 64>
Rosa Maltoni
Rosa Maltoni (married Mussolini; 22 April 1858 - 19 February 1905) was the mother of Italian Fascist founder and leader Benito Mussolini. Maltoni was a Catholic
schoolteacher who married Alessandro Mussolini. After Benito, Rosa had three more children, Arnaldo, Laura, and Edvige. She died of meningitis in 1905.
</item 64>

<item 65>
Antonia the Elder
Antonia Major also known as Julia Antonia Major (Latin: Antonia Maior, "PIR" A 884) (born August/September 39 BC), also known as Antonia the Elder, was a
daughter of Triumvir Mark Antony and Octavia the Younger and a relative of the first Roman emperors of the Julio-Claudian dynasty. She was a niece of the first
emperor Augustus, step cousin of the emperor Tiberius, paternal great-aunt of the emperor Caligula, maternal aunt and great-aunt-in law of the emperor Claudius,
and paternal grandmother and maternal great-great aunt of the emperor Nero.
</item 65>

<item 66>
Middle Ages
Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance". Literacy increased, as did
development in the arts, architecture and jurisprudence, as well as liturgical and scriptural studies. The English monk Alcuin (d. 804) was invited to Aachen
and brought the education available in the monasteries of Northumbria. Charlemagne's chancery—or writing office—made use of a new script today known as
Carolingian minuscule,[M] allowing a common writing style that advanced communication across much of Europe. Charlemagne sponsored changes in church liturgy,
imposing the Roman form of church service on his domains, as well as the Gregorian chant in liturgical music for the churches. An important activity for
scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics, with the aim of encouraging learning.
New works on religious topics and schoolbooks were also produced. Grammarians of the period modified the Latin language, changing it from the Classical Latin of
the Roman Empire into a more flexible form to fit the needs of the church and government.
</item 66>

<item 67>
Albert Order
The Albert Order () was created on 31 December 1850 by King Frederick Augustus II of Saxony to commemorate Albert III, Duke of Saxony (known as Albert the
Bold). It was to be awarded to anyone who had served the state well, for civil virtue, science and art.
</item 67>

<item 68>
Fastrada
Fastrada became the third wife of Charlemagne, marrying him in October 783 at Worms, Germany, a few months after Queen Hildegard’s death. A probable reason
behind the marriage was to solidify a Frankish alliance east of the Rhine when Charles was still fighting the Saxons.
</item 68>

<item 69>
Radulphe
Radulphe (also spelled Radulph, Rodolphe, etc.) was a French monk who, without permission from his superiors, left his monastery in France and travelled to the
Rhine Valley during the Second Crusade (1147–49) where he preached "that the Jews should be slain as the enemies of the Christian religion."
</item 69>

<item 70>
Athanasius of Alexandria
With characteristic energy he set to work to re-establish the somewhat shattered fortunes of the orthodox party and to purge the theological atmosphere of
uncertainty. To clear up the misunderstandings that had arisen in the course of the previous years, an attempt was made to determine still further the
significance of the Nicene formularies. In the meanwhile, Julian, who seems to have become suddenly jealous of the influence that Athanasius was exercising at
Alexandria, addressed an order to Ecdicius, the Prefect of Egypt, peremptorily commanding the expulsion of the restored primate, on the ground that he had never
been included in the imperial act of clemency. The edict was communicated to the bishop by Pythicodorus Trico, who, though described in the "Chronicon
Athanasianum" (XXXV) as a "philosopher", seems to have behaved with brutal insolence. On 23 October the people gathered about the proscribed bishop to protest
against the emperor's decree; but Athanasius urged them to submit, consoling them with the promise that his absence would be of short duration.
</item 70>

<item 71>
Maria Luisa of Savoy
Maria Luisa of Savoy (Maria Luisa Gabriella; 17 September 1688 – 14 February 1714) was a queen consort of Spain by marriage to Philip V of Spain. She acted as
Regent of Spain during the absence of her spouse from 1702 until 1703, and had great influence over him as his adviser, while she was herself in turn influenced
by the Princesse des Ursins.
</item 71>

<item 72>
Hermine Kittel
Hermine Kittel (December 2, 1879 – April 7, 1948) was an Austrian contralto from Vienna. She studied singing with Amalie Materna in Vienna. She made her
operatic debut in 1897 in Ljubljana. Kittle first sang under Gustav Mahler at the Vienna Hofoper (Vienna State Opera) and later premiered in a revision of
"Ariadne auf Naxos". She sang at the Bayreuth Festival in 1902 and 1908, where she sang Erda in "Der Ring des Nibelungen". She also sang at the Salzburg
Festival, where she often played Marcellina in "The Marriage of Figaro".
</item 72>

<item 73>
The Vet's Daughter
"The Vet's Daughter" is the fictional tale of Alice Rowlands, the daughter of a South London veterinarian in the Edwardian era. Alice's father is a bully who
rules their repressed house through terror. Alice's frail mother dies and is swiftly replaced in the family home by her father's brash and sexually savvy new
girlfriend. The confusion and abuse heaped on Alice combined with her ultimate optimism lead to her discovering her own occult powers, with disastrous results.
The quality of the writing and of that "innocent eye which observes with childlike simplicity the most fantastic or the most ominous occurrence" was praised by
Graham Greene.
</item 73>

<item 74>
Catharina Wallenstedt
Catharina Wallenstedt was the daughter of Bishop Laurentius Olai Wallius and Catharina Tidemansdotter, and was alongside her siblings ennobled in 1650. She was
maid of honour to Queen Christina of Sweden in 1649–1655. In 1655 she married Edvard Ehrenstéen (died 1686). She was the mother-in-law to Nils Gyldenstolpe and
Arvid Horn.
</item 74>

<item 75>
Pope Paul VI
He saw himself as a humble servant for a suffering humanity and demanded significant changes of the rich in North America and Europe in favour of the poor in
the Third World. His positions on birth control, promulgated most famously in the 1968 encyclical Humanae vitae, and other political issues, were often
controversial, especially in Western Europe and North America.
</item 75>

<item 76>
The Woman in the Advocate's Gown
The Woman in the Advocate's Gown (German: Die Frau im Talar) is a 1929 Norwegian-German silent drama film directed by Adolf Trotz and starring Aud Egede-Nissen,
Paul Richter and Fritz Kortner. A female lawyer commits suicide after discovering the forgery case she is prosecuting had been committed by her own father.
</item 76>

<item 77>
Mildburh
Mildburh was a daughter of Merewalh, King of the Mercian sub-kingdom of Magonsaete, and Domne Eafe. She was the older sister of Saint Mildrith and Saint
Mildgytha. The three sisters have been likened to the three theological virtues: Milburh to faith, Mildgytha to hope, and Mildrith to charity.
</item 77>

<item 78>
Alatri Cathedral
Alatri Cathedral, otherwise the Basilica of Saint Paul (; "Basilica concattedrale di San Paolo apostolo"), is a Roman Catholic cathedral in Alatri, Lazio,
Italy, dedicated to Saint Paul. It was formerly the cathedral of the Diocese of Alatri. Since 30 September 1986 it has been a co-cathedral of the Diocese of
Anagni-Alatri. Pope Pius XII declared it a basilica minor on 10 September 1950.
</item 78>

<item 79>
Ancilla College
Ancilla College, near Donaldson, Indiana, is a two-year private liberal arts college that admits both men and women students. Ancilla College was founded by the
Poor Handmaids of Jesus Christ in 1937 as an extension of DePaul University for the training of novices and candidates of the Poor Handmaids of Jesus Christ. In
1966 the college started admitting the public as a private liberal arts community college. Ancilla College focuses on serving the seven surrounding counties of
Indiana. Ancilla College grants associate degrees in multiple programs, from which Ancilla graduates may easily transfer to a four-year college or university,
especially via the transfer agreements that Ancilla College has with 14 Indiana colleges and universities. The Latin word "ancilla" means "handmaid or servant,"
a reference to the college's sponsor, The Poor Handmaids of Jesus Christ.
</item 79>

<item 80>
Tiberius Coruncanius
Tiberius Coruncanius (died 241 BC) was a consul of the Roman Republic in 280 BC. As a military commander in that year and the following, he was known for the
battles against Pyrrhus of Epirus that led to the expression "Pyrrhic victory". He was the first plebeian Pontifex Maximus, and possibly the first teacher of
Roman law to offer public instruction.
</item 80>

<item 81>
Svatopluk II
Svatopluk II or Svätopluk II (Latin: "Zentobolchus") was a member of the House of Mojmír and Prince in Moravia (maybe of Nitra) from 894 to 899, as which he
strove to control all of Great Moravia.
</item 81>

<item 82>
Portrait of Lavinia Vecellio
Portrait of Lavinia Vecellio is a c.1545 portrait by Tiziano Vecellio (Titian) of his daughter Lavinia. This oil on wood painting is held in the Museo di
Capodimonte, Naples.
</item 82>

<item 83>
Apronia
Saint Apronia () was a nun and saint of the sixth century. She was born near Trier, and was the sister of Bishop Aprus of Toul, from whom she received the veil.
She is recorded as having died at a convent in Troyes. Her feast day is July 15.
</item 83>

<item 84>
Mosaic
In the following century Ravenna, the capital of the Western Roman Empire, became the center of late Roman mosaic art (see details in Ravenna section). Milan
also served as the capital of the western empire in the 4th century. In the St Aquilinus Chapel of the Basilica of San Lorenzo, mosaics executed in the late 4th
and early 5th centuries depict Christ with the Apostles and the Abduction of Elijah; these mosaics are outstanding for their bright colors, naturalism and
adherence to the classical canons of order and proportion. The surviving apse mosaic of the Basilica of Sant'Ambrogio, which shows Christ enthroned between
Saint Gervasius and Saint Protasius and angels before a golden background date back to the 5th and to the 8th century, although it was restored many times
later. The baptistery of the basilica, which was demolished in the 15th century, had a vault covered with gold-leaf tesserae, large quantities of which were
found when the site was excavated.
</item 84>

<item 85>
Katharina von Bora
Katharina von Bora (; 29 January 1499 – 20 December 1552), after her wedding Katharina Luther, also referred to as "die Lutherin" ("the Lutheress"), was the
wife of Martin Luther, German reformer and a seminal figure of the Protestant Reformation. Beyond what is found in the writings of Luther and some of his
contemporaries, little is known about her. Despite this, Katharina is often considered one of the most important participants in the Reformation because of her
role in helping to define Protestant family life and setting the tone for clergy marriages.
</item 85>

<item 86>
3rd Alpine Division Julia
The 3rd Alpine Division "Julia" was a World War II light Infantry division of the Italian Army, specializing in Mountain Combat. The "Alpini" that formed the
divisions are a highly decorated and elite mountain corps of the Italian Army comprising both infantry and artillery units. Today the traditions and name of the
3rd Alpine Division Julia are carried on by the Alpine Brigade Julia.
</item 86>

<item 87>
Cecily of York
Cecily of York, Viscountess Welles (20 March 1469 – 24 August 1507) was an English princess and the third, but eventual second surviving, daughter of Edward IV,
King of England and his queen consort Elizabeth Woodville, daughter of Richard Woodville, 1st Earl Rivers and Jacquetta of Luxembourg. She was First Lady of the
Bedchamber to the queen in 1485–1487.
</item 87>

<item 88>
Minnie Cumnock Blodgett
Minnie Cumnock Blodgett (1862–1931) graduated from Vassar College in 1884, later becoming a trustee (1917–1931). She is the mother of Katharine Blodgett Hadley
(VC '20), who was also a Vassar trustee (1942–1954), and was chairman of the Board (1945–1952).
</item 88>

<item 89>
Alboin
Alboin was probably born in the 530s in Pannonia, the son of Audoin and his wife, Rodelinda. She may have been the niece of King Theodoric and betrothed to
Audoin through the mediation of Emperor Justinian. Like his father, Alboin was raised a pagan, although Audoin had at one point attempted to gain Byzantine
support against his neighbours by professing himself a Christian. Alboin took as his first wife the Christian Chlothsind, daughter of the Frankish King
Chlothar. This marriage, which took place soon after the death of the Frankish ruler Theudebald in 555, is thought to reflect Audoin's decision to distance
himself from the Byzantines, traditional allies of the Lombards, who had been lukewarm when it came to supporting Audoin against the Gepids. The new Frankish
alliance was important because of the Franks' known hostility to the Byzantine empire, providing the Lombards with more than one option.
</item 89>

<item 90>
John Peter Altgeld
John Peter Altgeld (December 30, 1847 – March 12, 1902) was an American politician and the 20th Governor of Illinois, serving from 1893 until 1897. He was the
first Democrat to govern that state since the 1850s. A leading figure of the Progressive movement, Altgeld signed workplace safety and child labor laws,
pardoned three of the men convicted in the Haymarket Affair, and rejected calls in 1894 to break up the Pullman strike by force. In 1896 he was a leader of the
progressive wing of the Democratic Party, opposing President Grover Cleveland and the conservative Bourbon Democrats. He was defeated for reelection in 1896 in
an intensely fought, bitter campaign.
</item 90>

<item 91>
Polemon II of Pontus
Polemon II's father died in 8 BC. His mother then married King Archelaus of Cappadocia, and the family had moved to Cappadocia, where Polemon II was raised,
along with his siblings, at the court of his stepfather. Archelaus died in 17, whereupon Polemon II and his mother moved back to Pontus. From 17 until 38,
Polemon II lived as a private citizen in Pontus and assisted his mother in the administration of their realm. When his mother died in 38, Polemon II succeeded
his mother as the sole ruler of Pontus, Colchis and Cilicia.
</item 91>

<item 92>
Alcidice
Alcidice (Ancient Greek: Ἀλκιδίκη) was in Greek mythology the daughter of Aleus, king of Arcadia. She married Salmoneus, king of Elis and bore a daughter, Tyro.
After her death Salmoneus married Sidero.
</item 92>

<item 93>
La fida ninfa
La fida ninfa ("The Faithful Nymph") is an opera by Antonio Vivaldi to a libretto by Scipione Maffei. The opera was first performed for the opening of the
Teatro Filarmonico in Verona on 6 January 1732. Among the arias is "Alma oppressa de sorte crudele" ("Soul oppressed by cruel fate").
</item 93>

<item 94>
The Worship of Venus
The Worship of Venus is an oil on canvas painting by the Italian artist Titian completed between 1518–1519, housed at the Museo del Prado in Madrid, Spain. It
describes a Roman rite of worship conducted in honour of the goddess Venus each 1 April. On this occasion, women would make offerings to representations of the
goddess so as to cleanse "every blemish on their bodies".
</item 94>

<item 95>
Violante (Titian)
Violante is an oil painting attributed to Titian, dated to around 1515 and now held at the Kunsthistorisches Museum in Vienna.
</item 95>

<item 96>
Valencia
On 9 July 2006, during Mass at Valencia's Cathedral, Our Lady of the Forsaken Basilica, Pope Benedict XVI used, at the World Day of Families, the Santo Caliz, a
1st-century Middle-Eastern artifact that some Catholics believe is the Holy Grail. It was supposedly brought to that church by Emperor Valerian in the 3rd
century, after having been brought by St. Peter to Rome from Jerusalem. The Santo Caliz (Holy Chalice) is a simple, small stone cup. Its base was added in
Medieval Times and consists of fine gold, alabaster and gem stones.
</item 96>

<item 97>
Marian reforms
The Marian reforms of 107 BC were a group of military reforms initiated by Gaius Marius, a statesman and general of the Roman Republic.
</item 97>

<item 98>
Atalia
The original Athaliah was a Biblical queen of Judea, whom the Bible presents as a tyrannical usurper and idolater. Used, though not commonly, as a female first
name in Israel, Atalia is a secularist name associated with the sector of Israeli society which tends to rebel against old traditions and conventions and seek
new ways. This meaning is obvious to Israeli audiences, and clearly has some relevance to the film's themes.
</item 98>

<item 99>
Alma mater
Before its current usage, alma mater was an honorific title for various Latin mother goddesses, especially Ceres or Cybele, and later in Catholicism for the
Virgin Mary. It entered academic usage when the University of Bologna adopted the motto Alma Mater Studiorum ("nurturing mother of studies"), which describes
its heritage as the oldest operating university in the Western world. It is related to alumnus, a term used for a university graduate that literally means a
"nursling" or "one who is nourished".
</item 99>

<item 100>
Religion in ancient Rome
In 295, a certain Maximilian refused military service; in 298 Marcellus renounced his military oath. Both were executed for treason; both were Christians. At
some time around 302, a report of ominous haruspicy in Diocletian's domus and a subsequent (but undated) dictat of placatory sacrifice by the entire military
triggered a series of edicts against Christianity. The first (303 AD) "ordered the destruction of church buildings and Christian texts, forbade services to be
held, degraded ofﬁcials who were Christians, re-enslaved imperial freedmen who were Christians, and reduced the legal rights of all Christians... [Physical] or
capital punishments were not imposed on them" but soon after, several Christians suspected of attempted arson in the palace were executed. The second edict
threatened Christian priests with imprisonment and the third offered them freedom if they performed sacrifice. An edict of 304 enjoined universal sacrifice to
traditional gods, in terms that recall the Decian edict.
</item 100>
=== END ITEM id=0c302971d87ff156 ===
