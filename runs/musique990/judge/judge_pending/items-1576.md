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

=== ITEM id=cda0d6e7fab4da4e ===
Gold sentences and facts:
Sentence 0: The climate in Southeast Asia is mainly tropical–hot and humid all year round with plentiful rainfall. Northern Vietnam and the Myanmar Himalayas are the only regions in Southeast Asia that feature a subtropical climate, which has a cold winter with snow. The majority of Southeast Asia has a wet and dry season caused by seasonal shift in winds or monsoon. The tropical rain belt causes additional rainfall during the monsoon season. The rain forest is the second largest on earth (with the Amazon being the largest). An exception to this type of climate and vegetation is the mountain areas in the northern region, where high altitudes lead to milder temperatures and drier landscape. Other parts fall out of this climate because they are desert like.
  Fact 0.0: The climate in Southeast Asia is mainly tropical-hot and humid all year round.
  Fact 0.1: The climate in Southeast Asia has plentiful rainfall.
  Fact 0.2: Northern Vietnam is one of the only regions in Southeast Asia with a subtropical climate.
  Fact 0.3: The Myanmar Himalayas is one of the only regions in Southeast Asia with a subtropical climate.
  Fact 0.4: The subtropical climate has a cold winter with snow.
  Fact 0.5: The majority of Southeast Asia has a wet and dry season caused by seasonal shift in winds or monsoon.
  Fact 0.6: The tropical rain belt causes additional rainfall during the monsoon season.
  Fact 0.7: The rain forest is the second largest on earth.
  Fact 0.8: The Amazon is the largest rain forest on earth.
  Fact 0.9: An exception to this type of climate and vegetation is the mountain areas in the northern region.
  Fact 0.10: In the northern mountain areas, high altitudes lead to milder temperatures and drier landscape.
  Fact 0.11: Other parts fall out of this climate because they are desert-like.
Sentence 1: Islam is the most widely practised religion in Southeast Asia, numbering approximately 240 million adherents which translate to about 40% of the entire population, with majorities in Indonesia, Brunei, Malaysia and in Southern Philippines with Indonesia as the largest and most populated Muslim country around the world. Countries in Southeast Asia practice many different religions. Buddhism is predominant in Thailand, Cambodia, Laos, Burma, Vietnam and Singapore. Ancestor worship and Confucianism are also widely practised in Vietnam and Singapore. Christianity is predominant in the Philippines, eastern Indonesia, East Malaysia and East Timor. The Philippines has the largest Roman Catholic population in Asia. East Timor is also predominantly Roman Catholic due to a history of Portuguese rule.
  Fact 1.0: Islam is the most widely practised religion in Southeast Asia.
  Fact 1.1: Islam has approximately 240 million adherents in Southeast Asia.
  Fact 1.2: Islam's adherents make up about 40% of the entire population of Southeast Asia.
  Fact 1.3: Islam is a majority religion in Indonesia, Brunei, Malaysia and Southern Philippines.
  Fact 1.4: Indonesia is the largest and most populated Muslim country in the world.
  Fact 1.5: Countries in Southeast Asia practice many different religions.
  Fact 1.6: Buddhism is predominant in Thailand, Cambodia, Laos, Burma, Vietnam and Singapore.
  Fact 1.7: Ancestor worship is widely practised in Vietnam and Singapore.
  Fact 1.8: Confucianism is widely practised in Vietnam and Singapore.
  Fact 1.9: Christianity is predominant in the Philippines, eastern Indonesia, East Malaysia and East Timor.
  Fact 1.10: The Philippines has the largest Roman Catholic population in Asia.
  Fact 1.11: East Timor is predominantly Roman Catholic due to a history of Portuguese rule.
Sentence 2: Islam arrived 1,400 years ago in Zhejiang. Today Islam is practiced by a small number of people including virtually all the Hui Chinese living in Zhejiang. Another religion present in the province is She shamanism (practiced by She ethnic minority).
  Fact 2.0: Islam arrived 1,400 years ago in Zhejiang.
  Fact 2.1: Islam is practiced today by a small number of people in Zhejiang.
  Fact 2.2: Islam is practiced by virtually all the Hui Chinese living in Zhejiang.
  Fact 2.3: Another religion present in Zhejiang is She shamanism.
  Fact 2.4: She shamanism is practiced by the She ethnic minority.

Retrieved items:
<item 1>
Catholic Church in Lesotho
Many Christians still practice their traditional cultural beliefs and rituals along with Christianity. The Catholic Church has fused some aspects of local
culture into its services. For example, the singing of hymns during services has developed into a local and traditional way of singing (a repetitive call and
response style) in Sesotho, the indigenous language, as well as English. In addition priests are seen dressed in local dress during services.
</item 1>

<item 2>
Nanjing
As the center of the empire, early-Ming Nanjing had worldwide connections. It was home of the admiral Zheng He, who went to sail the Pacific and Indian Oceans,
and it was visited by foreign dignitaries, such as a king from Borneo (Boni 渤泥), who died during his visit to China in 1408. The Tomb of the King of Boni, with
a spirit way and a tortoise stele, was discovered in Yuhuatai District (south of the walled city) in 1958, and has been restored.
</item 2>

<item 3>
Norfolk Island
Sixty-two percent of islanders are Christians. After the death of the first chaplain Rev G. H. Nobbs in 1884, a Methodist church was formed and in 1891 a
Seventh-day Adventist congregation led by one of Nobbs' sons. Some unhappiness with G. H. Nobbs, the more organised and formal ritual of the Church of England
service arising from the influence of the Melanesian Mission, decline in spirituality, the influence of visiting American whalers, literature sent by Christians
overseas impressed by the Pitcairn story, and the adoption of Seventh-day Adventism by the descendants of the mutineers still on Pitcairn, all contributed to
these developments. The Roman Catholic Church began work in 1957 and in the late 1990s a group left the former Methodist (then Uniting Church) and formed a
charismatic fellowship. In 2011, 34 percent of the ordinary residents identified as Anglican, 13 percent as Uniting Church, 12 percent as Roman Catholic and
three percent as Seventh-day Adventist. Nine percent were from other religions. Twenty four percent had no religion, and seven percent did not indicate a
religion.
</item 3>

<item 4>
Hokkien
Quite a few words from the variety of Old Chinese spoken in the state of Wu (where the ancestral language of Min and Wu dialect families originated and which
was likely influenced by the Chinese spoken in the state of Chu which itself was not founded by Chinese speakers),[citation needed] and later words from Middle
Chinese as well, have retained the original meanings in Hokkien, while many of their counterparts in Mandarin Chinese have either fallen out of daily use, have
been substituted with other words (some of which are borrowed from other languages while others are new developments), or have developed newer meanings. The
same may be said of Hokkien as well, since some lexical meaning evolved in step with Mandarin while others are wholly innovative developments.
</item 4>

<item 5>
Hokkien
In 677 (during the reign of Emperor Gaozong), Chen Zheng (陳政), together with his son Chen Yuanguang (陳元光), led a military expedition to pacify the rebellion in
Fujian. They settled in Zhangzhou and brought the Middle Chinese phonology of northern China during the 7th century into Zhangzhou; In 885, (during the reign of
Emperor Xizong of Tang), the two brothers Wang Chao (王潮) and Wang Shenzhi (王審知), led a military expedition force to pacify the Huang Chao rebellion. They
brought the Middle Chinese phonology commonly spoken in Northern China into Zhangzhou. These two waves of migrations from the north generally brought the
language of northern Middle Chinese into the Fujian region. This then gradually evolved into the Zhangzhou dialect.
</item 5>

<item 6>
Culture of India
According to the 2011 census, 79.8% of the population of India practice Hinduism. Islam (14.2%), Christianity (2.3%), Sikhism (1.7%), Buddhism (0.7%) and
Jainism (0.4%) are the other major religions followed by the people of India. Many tribal religions, such as Sarnaism, are found in India, though these have
been affected by major religions such as Hinduism, Buddhism, Islam and Christianity. Jainism, Zoroastrianism, Judaism, and the Bahá'í Faith are also influential
but their numbers are smaller. Atheism and agnostics also have visible influence in India, along with a self-ascribed tolerance to other faiths. According to a
study conducted by the Pew Research Centre, India will have world's largest populations of Hindus and Muslims by 2050. India is expected to have about 311
million Muslims making up around 19–20% of the population and yet about 1.3 billion Hindus are projected to live in India comprising around 76% of the
population.
</item 6>

<item 7>
Sino-Tibetan relations during the Ming dynasty
As evident in his imperial edicts, the Hongwu Emperor was well aware of the Buddhist link between Tibet and China and wanted to foster it. Rolpe Dorje, 4th
Karmapa Lama (1340–1383) rejected the Hongwu Emperor's invitation, although he did send some disciples as envoys to the court in Nanjing. The Hongwu Emperor
also entrusted his guru Zongluo, one of many Buddhist monks at court, to head a religious mission into Tibet in 1378–1382 in order to obtain Buddhist texts.
</item 7>

<item 8>
Nanjing
The first emperor of the Ming dynasty, Zhu Yuanzhang (the Hongwu Emperor), who overthrew the Yuan dynasty, renamed the city Yingtian, rebuilt it, and made it
the dynastic capital in 1368. He constructed a 48 km (30 mi) long city wall around Yingtian, as well as a new Ming Palace complex, and government halls. It took
200,000 laborers 21 years to finish the project. The present-day City Wall of Nanjing was mainly built during that time and today it remains in good condition
and has been well preserved. It is among the longest surviving city walls in China. The Jianwen Emperor ruled from 1398 to 1402.
</item 8>

<item 9>
Hokkien
Xiamen dialect, sometimes known as Amoy, is the main dialect spoken in the Chinese city of Xiamen and its surrounding regions of Tong'an and Xiang'an, both of
which are now included in the Greater Xiamen area. This dialect developed in the late Ming dynasty when Xiamen was increasingly taking over Quanzhou's position
as the main port of trade in southeastern China. Quanzhou traders began travelling southwards to Xiamen to carry on their businesses while Zhangzhou peasants
began traveling northwards to Xiamen in search of job opportunities. It is at this time when a need for a common language arose. The Quanzhou and Zhangzhou
varieties are similar in many ways (as can be seen from the common place of Henan Luoyang where they originated), but due to differences in accents,
communication can be a problem. Quanzhou businessmen considered their speech to be the prestige accent and considered Zhangzhou's to be a village dialect. Over
the centuries, dialect leveling occurred and the two speeches mixed to produce the Amoy dialect.
</item 9>

<item 10>
Eswatini
83% of the total population adheres to Christianity, making it the most common religion in Swaziland. Anglican, Protestant and indigenous African churches,
including African Zionist, constitute the majority of the Christians (40%), followed by Roman Catholicism at 20% of the population. On 18 July 2012, Ellinah
Wamukoya, was elected Anglican Bishop of Swaziland, becoming the first woman to be a bishop in Africa. 15% of the population follows traditional religions;
other non-Christian religions practised in the country include Islam (1%), the Bahá'í Faith (0.5%), and Hinduism (0.2%). There are 14 Jewish families.
</item 10>

<item 11>
Switzerland
Christianity is the predominant religion of Switzerland (about 71% of resident population and 75% of Swiss citizens), divided between the Catholic Church
(38.21% of the population), the Swiss Reformed Church (26.93%), further Protestant churches (2.89%) and other Christian denominations (2.79%). There has been a
recent rise in Evangelicalism. Immigration has brought Islam (4.95%) and Eastern Orthodoxy (around 2%) as sizeable minority religions. According to a 2015 poll
by Gallup International, 12% of Swiss people self-identified as "convinced atheists."
</item 11>

<item 12>
Indigenous peoples of the Americas
The territory of modern-day Mexico was home to numerous indigenous civilizations prior to the arrival of the Spanish conquistadores: The Olmecs, who flourished
from between 1200 BCE to about 400 BCE in the coastal regions of the Gulf of Mexico; the Zapotecs and the Mixtecs, who held sway in the mountains of Oaxaca and
the Isthmus of Tehuantepec; the Maya in the Yucatan (and into neighbouring areas of contemporary Central America); the Purépecha in present-day Michoacán and
surrounding areas, and the Aztecs/Mexica, who, from their central capital at Tenochtitlan, dominated much of the centre and south of the country (and the
non-Aztec inhabitants of those areas) when Hernán Cortés first landed at Veracruz.
</item 12>

<item 13>
Han dynasty
The waterwheel appeared in Chinese records during the Han. As mentioned by Huan Tan in about 20 AD, they were used to turn gears that lifted iron trip hammers,
and were used in pounding, threshing and polishing grain. However, there is no sufficient evidence for the watermill in China until about the 5th century. The
Nanyang Commandery Administrator Du Shi (d. 38 AD) created a waterwheel-powered reciprocator that worked the bellows for the smelting of iron. Waterwheels were
also used to power chain pumps that lifted water to raised irrigation ditches. The chain pump was first mentioned in China by the philosopher Wang Chong in his
1st-century-AD Balanced Discourse.
</item 13>

<item 14>
New Zealand
Christianity is the predominant religion in New Zealand, although its society is among the most secular in the world. In the 2013 census, 55.0% of the
population identified with one or more religions, including 49.0% identifying as Christians. Another 41.9% indicated that they had no religion. The main
Christian denominations are, by number of adherents, Roman Catholicism (12.6%), Anglicanism (11.8%), Presbyterianism (8.5%) and "Christian not further defined"
(i.e. people identifying as Christian but not stating the denomination, 5.5%). The Māori-based Ringatū and Rātana religions (1.4%) are also Christian in origin.
Immigration and demographic change in recent decades has contributed to the growth of minority religions, such as Hinduism (2.1%), Buddhism (1.5%), Islam (1.2%)
and Sikhism (0.5%). The Auckland Region exhibited the greatest religious diversity.
</item 14>

<item 15>
Guangling District
Guangling District () is one of three districts of Yangzhou, Jiangsu province, China. The district includes the eastern half of Yangzhou's main urban area
(including Yangzhou's historic center within the former city wall), and the city's eastern suburbs. The other half of the city's main urban area is in Hanjiang
District.
</item 15>

<item 16>
Amazon rainforest
As indigenous territories continue to be destroyed by deforestation and ecocide, such as in the Peruvian Amazon indigenous peoples' rainforest communities
continue to disappear, while others, like the Urarina continue to struggle to fight for their cultural survival and the fate of their forested territories.
Meanwhile, the relationship between non-human primates in the subsistence and symbolism of indigenous lowland South American peoples has gained increased
attention, as have ethno-biology and community-based conservation efforts.
</item 16>

<item 17>
Sport
Artifacts and structures suggest sport in China as early as 2000 BC. Gymnastics appears to have been popular in China's ancient past. Monuments to the Pharaohs
indicate that a number of sports, including swimming and fishing, were well-developed and regulated several thousands of years ago in ancient Egypt. Other
Egyptian sports included javelin throwing, high jump, and wrestling. Ancient Persian sports such as the traditional Iranian martial art of Zourkhaneh had a
close connection to warfare skills. Among other sports that originated in ancient Persia are polo and jousting.
</item 17>

<item 18>
Water resources of China
Chinese environmental activist and journalist Ma Jun warned in 2006 that China is facing a water crisis that includes water shortages, water pollution and a
deterioration in water quality. Ma argued that 400 out of 600 cities in China are facing water shortages to varying degrees, including 30 out of the 32 largest
cities. Furthermore, Ma argued, discharges of waste water have increased continually over the years 2001 - 2006, and that 300 million peasants' drinking water
is not safe. He warned: ``In the north, due to the drying up of the surface water, the underground water has been over-extracted. The water shortage in the
north could have drastic affects because almost half of China's population lives on only 15 percent of its water. The situation is not sustainable. Though the
south has abundant water, there is a lack of clean water due to serious water pollution. Even water - abundant deltas like the Yangtze and the Pearl River
suffer from water shortages. ''
</item 18>

<item 19>
Africa
Africans profess a wide variety of religious beliefs, and statistics on religious affiliation are difficult to come by since they are often a sensitive topic
for governments with mixed religious populations. According to the World Book Encyclopedia, Islam is the largest religion in Africa, followed by Christianity.
According to Encyclopædia Britannica, 45% of the population are Christians, 40% are Muslims, and 10% follow traditional religions. A small number of Africans
are Hindu, Buddhist, Confucianist, Baha'i, or Jewish. There is also a minority of people in Africa who are irreligious.
</item 19>

<item 20>
Southern Europe
The predominant religion is southern Europe is Christianity. Christianity spread throughout Southern Europe during the Roman Empire, and Christianity was
adopted as the official religion of the Roman Empire in the year 380 AD. Due to the historical break of the Christian Church into the western half based in Rome
and the eastern half based in Constantinople, different branches of Christianity are prodominent in different parts of Europe. Christians in the western half of
Southern Europe — e.g., Portugal, Spain, Italy — are generally Roman Catholic. Christians in the eastern half of Southern Europe — e.g., Greece, Macedonia — are
generally Greek Orthodox.
</item 20>

<item 21>
Xingning Basin
Xingning Basin, located in Xingning, China, is the largest basin in east Guangdong province. It spans 302 km. Ostracode fossils from at least a dozen species in
ten genera have been found there, from both the Early and Late Cretaceous.
</item 21>

<item 22>
Buddhism
Formal membership varies between communities, but basic lay adherence is often defined in terms of a traditional formula in which the practitioner takes refuge
in The Three Jewels: the Buddha, the Dharma (the teachings of the Buddha), and the Sangha (the Buddhist community). At the present time, the teachings of all
three branches of Buddhism have spread throughout the world, and Buddhist texts are increasingly translated into local languages. While in the West Buddhism is
often seen as exotic and progressive, in the East it is regarded as familiar and traditional. Buddhists in Asia are frequently well organized and well funded.
In countries such as Cambodia and Bhutan, it is recognized as the state religion and receives government support. Modern influences increasingly lead to new
forms of Buddhism that significantly depart from traditional beliefs and practices.
</item 22>

<item 23>
Hinduism in Singapore
Hindu religion and culture in Singapore can be traced back to the 7th century AD, when Temasek was a trading post of Hindu-Buddhist Srivijaya empire. A
millennium later, a wave of immigrants from southern India were brought to Singapore, mostly as coolies and indentured labourers by the British East India
Company and colonial British Empire. As with Malay peninsula, the British administration sought to stabilise a reliable labour force in its regional plantation
and trading activities; it encouraged Hindus to bring family through the "kangani" system of migration, settle, build temples and segregated it into a community
that later became Little India.
</item 23>

<item 24>
Mandate of Heaven
The prosperous Shang dynasty saw its rule filled with many outstanding accomplishments. Notably, the dynasty lasted for a considerable time during which 31
kings ruled over an extended period of 17 generations. During this period, the dynasty enjoyed a period of peace and tranquility in which citizens could make a
good living. The government was originally able to control most of its internal affairs due to the firm support provided by the people. As time went on,
however, the rulers' abuse of the other social classes led to social unrest and instability. The corruption in this dynasty created the conditions necessary for
a new ruling house to rise -- the Zhou dynasty. Rebellion against the Shang was led by Zhou Wu. They created the Mandate of Heaven to explain their right to
assume rule and presumed that the only way to hold the mandate was to rule well in the eyes of Heaven. They believed that the Shang ruling house had become
morally corrupt, and that the Shang leaders' loss of virtue entitled their own house to take over. The overthrow of the Shang Dynasty, they said, was in
accordance with the mandate given by Heaven.
</item 24>

<item 25>
Sino-Tibetan relations during the Ming dynasty
In order to seek out the Karmapa, the Yongle Emperor dispatched his eunuch Hou Xian and the Buddhist monk Zhi Guang (d. 1435) to Tibet. Traveling to Lhasa
either through Qinghai or via the Silk Road to Khotan, Hou Xian and Zhi Guang did not return to Nanjing until 1407.
</item 25>

<item 26>
Sino-Tibetan relations during the Ming dynasty
During the reign of the Jiajing Emperor (r. 1521–1567), the native Chinese ideology of Daoism was fully sponsored at the Ming court, while Tibetan Vajrayana and
even Chinese Buddhism were ignored or suppressed. Even the History of Ming states that the Tibetan lamas discontinued their trips to Ming China and its court at
this point. Grand Secretary Yang Tinghe under Jiajing was determined to break the eunuch influence at court which typified the Zhengde era, an example being the
costly escort of the eunuch Liu Yun as described above in his failed mission to Tibet. The court eunuchs were in favor of expanding and building new commercial
ties with foreign countries such as Portugal, which Zhengde deemed permissible since he had an affinity for foreign and exotic people.
</item 26>

<item 27>
Sino-Tibetan relations during the Ming dynasty
According to Chen, the Ming officer of Hezhou (modern day Linxia) informed the Hongwu Emperor that the general situation in Dbus and Gtsang "was under control,"
and so he suggested to the emperor that he offer the second Phagmodru ruler, Jamyang Shakya Gyaltsen, an official title. According to the Records of the
Founding Emperor, the Hongwu Emperor issued an edict granting the title "Initiation State Master" to Sagya Gyaincain, while the latter sent envoys to the Ming
court to hand over his jade seal of authority along with tribute of colored silk and satin, statues of the Buddha, Buddhist scriptures, and sarira.
</item 27>

<item 28>
Southeast Asia
The climate in Southeast Asia is mainly tropical–hot and humid all year round with plentiful rainfall. Northern Vietnam and the Myanmar Himalayas are the only
regions in Southeast Asia that feature a subtropical climate, which has a cold winter with snow. The majority of Southeast Asia has a wet and dry season caused
by seasonal shift in winds or monsoon. The tropical rain belt causes additional rainfall during the monsoon season. The rain forest is the second largest on
earth (with the Amazon being the largest). An exception to this type of climate and vegetation is the mountain areas in the northern region, where high
altitudes lead to milder temperatures and drier landscape. Other parts fall out of this climate because they are desert like.
</item 28>

<item 29>
Buddhism by country
Buddhism is a religion practiced by an estimated 488 million in the world, 495 million, or 535 million people as of the 2010s, representing 9% to 10% of the
world's total population.
</item 29>

<item 30>
Hinduism in India
Hinduism is the largest religion in India, with 81.2% of the population identifying themselves as Hindus, that accounts for 1.2 billion Hindus in India as of
National Census of India, while 12.2% of the population follow Islam and the remaining 6.6% adhere to other religions (such as Christianity, Sikhism, Buddhism,
Jainism, various indigenous ethnically - bound faiths, Atheism and Irreligion). The vast majority of Hindus in India belong to Shaivite and Vaishnavite
denominations. India is one of the three countries in the world (Nepal and Mauritius being the other two) where Hinduism is the majority.
</item 30>

<item 31>
Nanjing
Since then, the city experienced destruction and renewal many times.[citation needed] The area was successively part of Kuaiji, Zhang and Danyang prefectures in
Qin and Han dynasty, and part of Yangzhou region which was established as the nation's 13 supervisory and administrative regions in the 5th year of Yuanfeng in
Han dynasty (106 BC). Nanjing was later the capital city of Danyang Prefecture, and had been the capital city of Yangzhou for about 400 years from late Han to
early Tang.
</item 31>

<item 32>
Buddhism in the United States
Buddhism was introduced into the USA by Asian immigrants in the 19th century, when significant numbers of immigrants from East Asia began to arrive in the New
World. In the United States, immigrants from China entered around 1820, but began to arrive in large numbers following the 1849 California Gold Rush.
</item 32>

<item 33>
Zhejiang
The eleven prefecture-level divisions of Zhejiang are subdivided into 90 county-level divisions (36 districts, 20 county-level cities, 33 counties, and one
autonomous county). Those are in turn divided into 1,570 township-level divisions (761 towns, 505 townships, 14 ethnic townships, and 290 subdistricts).
Hengdian belongs to Jinhua, which is the largest base of shooting films and TV dramas in China. Hengdian is called "China's Hollywood".
</item 33>

<item 34>
Hokkien
There are many Hokkien speakers among overseas Chinese in Southeast Asia as well as in the United States. Many ethnic Han Chinese emigrants to the region were
Hoklo from southern Fujian, and brought the language to what is now Burma (Myanmar), Indonesia (the former Dutch East Indies) and present day Malaysia and
Singapore (formerly Malaya and the British Straits Settlements). Many of the Hokkien dialects of this region are highly similar to Taiwanese and Amoy. Hokkien
is reportedly the native language of up to 98.5% of the Chinese Filipino in the Philippines, among which is known locally as Lan-nang or Lán-lâng-oē ("Our
people’s language"). Hokkien speakers form the largest group of Chinese in Singapore, Malaysia and Indonesia.[citation needed]
</item 34>

<item 35>
Zhejiang
The predominant religions in Zhejiang are Chinese folk religions, Taoist traditions and Chinese Buddhism. According to surveys conducted in 2007 and 2009,
23.02% of the population believes and is involved in cults of ancestors, while 2.62% of the population identifies as Christian, decreasing from 3.92% in 2004.
The reports didn't give figures for other types of religion; 74.36% of the population may be either irreligious or involved in worship of nature deities,
Buddhism, Confucianism, Taoism, folk religious sects, and small minorities of Muslims.
</item 35>

<item 36>
Sanjiang Church
Sanjiang Church (三江基督教堂) was a Christian church located in Yongjia County, near Wenzhou, in Zhejiang Province, China. The church was completed in December 2013.
The city of Wenzhou is a port city believed to have China's largest Christian community. Local Christians claim as many as 15 percent of the residents
Christians with the majority being Protestant. British missionary George Stott had set up churches in this area towards the end of the 19th century.
</item 36>

<item 37>
One-child policy
Although the fertility rate began to decline, the Chinese government observed the global debate over a possible overpopulation catastrophe suggested by
organizations such as Club of Rome and Sierra Club. While visiting Europe in 1979, one of the top Chinese officials, Song Jian, read two influential books of
the movement, The Limits to Growth and A Blueprint for Survival. With a group of mathematicians, Song determined the correct population of China to be 700
million. A plan was prepared to reduce China's population to the desired level by 2080, with the one - child policy as one of the main instruments of social
engineering. In spite of some criticism inside the party, the plan (also referred to as the Family Planning Policy) was officially adopted in 1979. The plan
called for families to have one child each in order to curb a then - surging population and limit the demands for water and other resources, as well as to
alleviate social, economic, and environmental problems in China. The policy was formally implemented as a temporary measure on September 18, 1980.
</item 37>

<item 38>
History of Vietnam
In 207 BC, Qin warlord Triệu Đà (pinyin: Zhao Tuo) established his own independent kingdom in present - day Guangdong / Guangxi area. He proclaimed his new
kingdom as Nam Việt (pinyin: Nanyue), starting the Triệu dynasty. Triệu Đà later appointed himself a commandant of central Guangdong, closing the borders and
conquering neighboring districts and titled himself ``King of Nam Viet ''In 179 BC, he defeated King An Dương Vương and annexed Âu Lạc.
</item 38>

<item 39>
Zhejiang
The rapid development of religions in Zhejiang has driven the local committee of ethnic and religious affairs to enact measures to rationalise them in 2014,
variously named "Three Rectifications and One Demolition" operations or "Special Treatment Work on Illegally Constructed Sites of Religious and Folk Religion
Activities" according to the locality. These regulations have led to cases of demolition of churches and folk religion temples, or the removal of crosses from
churches' roofs and spires. An exemplary case was that of the Sanjiang Church.
</item 39>

<item 40>
Nanjing
Nanjing has been the educational centre in southern China for more than 1700 years. There are 75 institutions of higher learning till 2013. The number of
National key laboratories, National key disciplines and the academicians of Chinese Academy of Sciences and Chinese Academy of Engineering all rank third in the
nation. It boasts some of the most prominent educational institutions in the region, some of which are listed as follows:
</item 40>

<item 41>
Protestantism
Pentecostalism eventually spawned hundreds of new denominations, including large groups such as the Assemblies of God and the Church of God in Christ, both in
the United States and elsewhere. There are over 279 million Pentecostals worldwide, and the movement is growing in many parts of the world, especially the
global South. Since the 1960s, Pentecostalism has increasingly gained acceptance from other Christian traditions, and Pentecostal beliefs concerning Spirit
baptism and spiritual gifts have been embraced by non-Pentecostal Christians in Protestant and Catholic churches through the Charismatic Movement. Together,
Pentecostal and Charismatic Christianity numbers over 500 million adherents.
</item 41>

<item 42>
2011 Census of India
As per 2011 census, six major faiths - Hindus, Muslims, Christians, Sikhs, Buddhists, Jains make up over 99.4% of India's 1.21 billion population, while`` other
religions, persuasions'' (ORP) count is 8.2 million. Among the ORP faiths, six faiths - 4.957 million - strong Sarnaism, 1.026 million - strong Gond, 506,000 -
strong Sari, Donyi - Polo (302,000) in Arunachal Pradesh, Sanamahism (222,000) in Manipur, Khasi (138,000) in Meghalaya dominate. Maharashtra is having the
highest number of atheists in the country with 9,652 such people, followed by Kerala.
</item 42>

<item 43>
Jehovah's Witnesses
Jehovah's Witnesses believe their religion is a restoration of first-century Christianity. Doctrines of Jehovah's Witnesses are established by the Governing
Body, which assumes responsibility for interpreting and applying scripture. The Governing Body does not issue any single, comprehensive "statement of faith",
but prefers to express its doctrinal position in a variety of ways through publications published by the Watch Tower Society. Their publications teach that
doctrinal changes and refinements result from a process of progressive revelation, in which God gradually reveals his will and purpose, and that such
enlightenment or "new light" results from the application of reason and study, the guidance of the holy spirit, and direction from Jesus Christ and angels. The
Society also teaches that members of the Governing Body are helped by the holy spirit to discern "deep truths", which are then considered by the entire
Governing Body before it makes doctrinal decisions. The religion's leadership, while disclaiming divine inspiration and infallibility, is said to provide
"divine guidance" through its teachings described as "based on God's Word thus ... not from men, but from Jehovah."
</item 43>

<item 44>
Amazon rainforest
Wet tropical forests are the most species-rich biome, and tropical forests in the Americas are consistently more species rich than the wet forests in Africa and
Asia. As the largest tract of tropical rainforest in the Americas, the Amazonian rainforests have unparalleled biodiversity. One in ten known species in the
world lives in the Amazon rainforest. This constitutes the largest collection of living plants and animal species in the world.
</item 44>

<item 45>
Air Defense Identification Zone (East China Sea)
The East China Sea Air Defense Identification Zone (abbreviated ADIZ) is an Air Defense Identification Zone covering most of the East China Sea where the
People's Republic of China announced that it was introducing new air traffic restrictions in November 2013. The area consists of the airspace from about, and
including, the Japanese controlled Senkaku Islands (which are known as the Diaoyu Islands in mainland China and are claimed by mainland China as well as Taiwan)
north to South Korean-claimed Socotra Rock (known as Suyan Jiao in China). About half of the area overlaps with a Japanese ADIZ, while also overlapping to a
small extent with the South Korean and Taiwanese ADIZ. When introduced the Chinese initiative was controversial as requirements were imposed that other
countries with air defense identification zones do not impose and it included contested maritime areas. Critics said the move escalated the Senkaku Islands
dispute between China and Japan.
</item 45>

<item 46>
Liu Yin (Southern Han)
Liu Yin (劉隱) (874 – April 4, 911), formally Prince Xiang of Nanhai (南海襄王), later further posthumously honored Emperor Xiang (襄皇帝) with the temple name of
Liezong (烈宗) by his younger brother Liu Yan, was a warlord late in the Chinese dynasty Tang Dynasty and Tang's succeeding dynasty Later Liang of the Five
Dynasties and Ten Kingdoms period, who ruled Qinghai Circuit (清海, headquartered in modern Guangzhou, Guangdong) as its military governor ("Jiedushi"). It was on
the basis of his rule that Liu Yan was later able to establish the state of Southern Han.
</item 46>

<item 47>
Lion
Singapore derives its name from the Malay words singa (lion) and pora (city/fortress), which in turn is from the Tamil-Sanskrit சிங்க singa सिंह siṃha and पुर
புர pura, which is cognate to the Greek πόλις, pólis. According to the Malay Annals, this name was given by a fourteenth-century Sumatran Malay prince Sang Nila
Utama, who, on alighting the island after a thunderstorm, spotted an auspicious beast that appeared to be a lion on the shore.The lion is a common motif in
Chinese art; it was first used in art during the late Spring and Autumn period (fifth or sixth century BC) and became more popular during the Han Dynasty (206
BC – AD 220) when imperial guardian lions started to be placed in front of imperial palaces for protection. Because lions have never been native to China, early
depictions were somewhat unrealistic; after the introduction of Buddhist art to China in the Tang Dynasty after the sixth century AD, lions were usually
depicted wingless with shorter, thicker bodies and curly manes.
</item 47>

<item 48>
History of books
The first printing of books started in China and was during the Tang Dynasty (618 -- 907), but exactly when is not known. The oldest extant printed book is a
Tang Dynasty work of the Diamond Sutra and dates back to 868. When the Italian Catholic missionary Matteo Ricci visited Ming China, he wrote that there were
``exceedingly large numbers of books in circulation ''and noted that they were sold at very low prices.
</item 48>

<item 49>
Eritrea
According to recent estimates, 50% of the population adheres to Christianity, Islam 48%, while 2% of the population follows other religions including
traditional African religion and animism. According to a study made by Pew Research Center, 63% adheres to Christianity and 36% adheres to Islam. Since May
2002, the government of Eritrea has officially recognized the Eritrean Orthodox Tewahedo Church (Oriental Orthodox), Sunni Islam, the Eritrean Catholic Church
(a Metropolitanate sui juris) and the Evangelical Lutheran church. All other faiths and denominations are required to undergo a registration process. Among
other things, the government's registration system requires religious groups to submit personal information on their membership to be allowed to worship.
</item 49>

<item 50>
New Caledonia rain forests
The New Caledonia rain forests are a terrestrial ecoregion, located in New Caledonia in the South Pacific. It is a tropical moist broadleaf forest ecoregion,
part of the Australasia ecozone.
</item 50>

<item 51>
Protestantism
There are more than 900 million Protestants worldwide,[ad] among approximately 2.4 billion Christians.[ae] In 2010, a total of more than 800 million included
300 million in Sub-Saharan Africa, 260 million in the Americas, 140 million in Asia-Pacific region, 100 million in Europe and 2 million in Middle East-North
Africa. Protestants account for nearly forty percent of Christians worldwide and more than one tenth of the total human population. Various estimates put the
percentage of Protestants in relation to the total number of world's Christians at 33%, 36%, 36.7%, and 40%, while in relation to the world's population at
11.6% and 13%.
</item 51>

<item 52>
Protestantism
A noteworthy development in 20th-century Protestant Christianity was the rise of the modern Pentecostal movement. Sprung from Methodist and Wesleyan roots, it
arose out of meetings at an urban mission on Azusa Street in Los Angeles. From there it spread around the world, carried by those who experienced what they
believed to be miraculous moves of God there. These Pentecost-like manifestations have steadily been in evidence throughout the history, such as seen in the two
Great Awakenings. Pentecostalism, which in turn birthed the Charismatic movement within already established denominations, continues to be an important force in
Western Christianity.
</item 52>

<item 53>
Nanjing
Zhu Yousong, however, fared a lot worse than his ancestor Zhu Yuanzhang three centuries earlier. Beset by factional conflicts, his regime could not offer
effective resistance to Qing forces, when the Qing army, led by the Manchu prince Dodo approached Jiangnan the next spring. Days after Yangzhou fell to the
Manchus in late May 1645, the Hongguang Emperor fled Nanjing, and the imperial Ming Palace was looted by local residents. On June 6, Dodo's troops approached
Nanjing, and the commander of the city's garrison, Zhao the Earl of Xincheng, promptly surrendered the city to them. The Manchus soon ordered all male residents
of the city to shave their heads in the Manchu queue way. They requisitioned a large section of the city for the bannermen's cantonment, and destroyed the
former imperial Ming Palace, but otherwise the city was spared the mass murders and destruction that befell Yangzhou.
</item 53>

<item 54>
Marshall Islands
Major religious groups in the Republic of the Marshall Islands include the United Church of Christ (formerly Congregational), with 51.5% of the population; the
Assemblies of God, 24.2%; the Roman Catholic Church, 8.4%; and The Church of Jesus Christ of Latter-day Saints (Mormons), 8.3%; Also represented are Bukot Nan
Jesus (also known as Assembly of God Part Two), 2.2%; Baptist, 1.0%; Seventh-day Adventists, 0.9%; Full Gospel, 0.7%; and the Baha'i Faith, 0.6%; Persons
without any religious affiliation account for a very small percentage of the population. There is also a small community of Ahmadiyya Muslims based in Majuro,
with the first mosque opening in the capital in September 2012.
</item 54>

<item 55>
Islam in India
Islam arrived in North India in the 12th century via the Turkic invasions and has since become a part of India's religious and cultural heritage. Over the
centuries, there has been significant integration of Hindu and Muslim cultures across India and Muslims have played a notable role in economics, politics, and
culture of India.
</item 55>

<item 56>
Protestantism
In European countries which were most profoundly influenced by the Reformation, Protestantism still remains the most practiced religion. These include the
Nordic countries and the United Kingdom. In other historical Protestant strongholds such as Germany, the Netherlands, Switzerland, Latvia, Estonia and Hungary,
it remains one of the most popular religions. Although Czech Republic was the site of one of the most significant pre-reformation movements, there are only few
Protestant adherents; mainly due to historical reasons like persecution of Protestants by the Catholic Habsburgs, restrictions during the Communist rule, and
also the ongoing secularization. Over the last several decades, religious practice has been declining as secularization has increased. According to a 2012 study
about Religiosity in the European Union in 2012 by Eurobarometer, Protestants made up 12% of the EU population. According to Pew Research Center, Protestants
constituted nearly one fifth (or 17.8%) of the continent's Christian population in 2010. Clarke and Beyer estimate that Protestants constituted 15% of all
Europeans in 2009, while Noll claims that less than 12% of them lived in Europe in 2010.
</item 56>

<item 57>
History of science
Seismology: To better prepare for calamities, Zhang Heng invented a seismometer in 132 CE which provided instant alert to authorities in the capital Luoyang
that an earthquake had occurred in a location indicated by a specific cardinal or ordinal direction. Although no tremors could be felt in the capital when Zhang
told the court that an earthquake had just occurred in the northwest, a message came soon afterwards that an earthquake had indeed struck 400 km (248 mi) to 500
km (310 mi) northwest of Luoyang (in what is now modern Gansu). Zhang called his device the 'instrument for measuring the seasonal winds and the movements of
the Earth' (Houfeng didong yi 候风地动仪), so-named because he and others thought that earthquakes were most likely caused by the enormous compression of trapped
air. See Zhang's seismometer for further details.
</item 57>

<item 58>
Chongzuo
Chóngzuǒ (; ) is a prefecture-level city in the south of Guangxi Zhuang Autonomous Region along the Sino-Vietnamese border. It is home to one of China's largest
Zhuang populations.
</item 58>

<item 59>
Toilet paper
The use of paper for hygiene has been recorded in China in the 6th century AD, with specifically manufactured toilet paper being mass - produced in the 14th
century. Modern commercial toilet paper originated in the 19th century, with a patent for roll - based dispensers being made in 1883.
</item 59>

<item 60>
Christian
As of the early 21st century, Christianity has approximately 2.4 billion adherents. The faith represents about a third of the world's population and is the
largest religion in the world. Christians have composed about 33 percent of the world's population for around 100 years. The largest Christian denomination is
the Roman Catholic Church, with 1.17 billion adherents, representing half of all Christians.
</item 60>

<item 61>
Sino-Tibetan relations during the Ming dynasty
During his travels beginning in 1403, Deshin Shekpa was induced by further exhortations by the Ming court to visit Nanjing by April 10, 1407. Norbu writes that
the Yongle Emperor, following the tradition of Mongol emperors and their reverence for the Sakya lamas, showed an enormous amount of deference towards Deshin
Shekpa. The Yongle Emperor came out of the palace in Nanjing to greet the Karmapa and did not require him to kowtow like a tributary vassal. According to Karma
Thinley, the emperor gave the Karmapa the place of honor at his left, and on a higher throne than his own. Rossabi and others describe a similar arrangement
made by Kublai Khan and the Sakya Phagpa lama, writing that Kublai would "sit on a lower platform than the Tibetan cleric" when receiving religious instructions
from him.
</item 61>

<item 62>
Zhongshan Bridge
The Zhongshan Bridge was the first permanent bridge over the Yellow River. The bridge located in Lanzhou, Gansu. Construction of the bridge began in 1907 and
the bridge was completed in 1909.
</item 62>

<item 63>
Nanjing
As in most of eastern China the ethnic makeup of Nanjing is predominantly Han nationality (98.56 percent), with 50 other minority nationalities. In 1999, 77,394
residents belonged to minority nationalities, among which the vast majority (64,832) were Hui nationalities, contributing 83.76 percent to the minority
population. The second and third largest minority groups were Manchu (2,311) and Zhuang (533) nationalities. Most of the minority nationalities resided in
Jianye District, comprising 9.13 percent of the district's population.
</item 63>

<item 64>
Nanjing
Nanjing, with a total land area of 6,598 square kilometres (2,548 sq mi), is situated in the heartland of drainage area of lower reaches of Yangtze River, and
in Yangtze River Delta, one of the largest economic zones of China. The Yangtze River flows past the west side and then north side of Nanjing City, while the
Ningzheng Ridge surrounds the north, east and south side of the city. The city is 300 kilometres (190 mi) west-northwest of Shanghai, 1,200 kilometres (750 mi)
south-southeast of Beijing, and 1,400 kilometres (870 mi) east-northeast of Chongqing. The downstream Yangtze River flows from Jiujiang, Jiangxi, through Anhui
and Jiangsu to East Sea, north to drainage basin of downstream Yangtze is Huai River basin and south to it is Zhe River basin, and they are connected by the
Grand Canal east to Nanjing.
</item 64>

<item 65>
Portugal
Despite the fact that humans have occupied the territory of Portugal for thousands of years, something still remains of the original vegetation. In Gerês both
deciduous and coniferous forests can be found, an extremely rare worldwide mature mediterranean forest remain in some parts of the Arrábida mountain and a
subtropical laurissilva forest, dating back to the Tertiary period, covers its largest continuous area in the world in the Madeira main island. Due to the human
population decrease and rural exodus, Pyrenean oak and other local native trees are colonizing many abandoned areas. Boar, Iberian red deer, roe deer, Iberian
wild goat, for example, are reported to be expanding greatly, during the last decades. Boars were found recently roaming at night inside large urban areas, like
in Setubal.
</item 65>

<item 66>
Nanjing
Archaeological discovery shows that "Nanjing Man" lived in more than 500 thousand years ago. Zun, a kind of wine vessel, was found to exist in Beiyinyangying
culture of Nanjing in about 5000 years ago. In the late period of Shang dynasty, Taibo of Zhou came to Jiangnan and established Wu state, and the first stop is
in Nanjing area according to some historians based on discoveries in Taowu and Hushu culture. According to legend,[which?] Fuchai, King of the State of Wu,
founded a fort named Yecheng (冶城) in today's Nanjing area in 495 BC. Later in 473 BC, the State of Yue conquered Wu and constructed the fort of Yuecheng (越城) on
the outskirts of the present-day Zhonghua Gate. In 333 BC, after eliminating the State of Yue, the State of Chu built Jinling Yi (金陵邑) in the western part of
present-day Nanjing. It was renamed Moling (秣陵) during reign of Qin Shi Huang. Since then, the city experienced destruction and renewal many times.
</item 66>

<item 67>
Modern history
The Qing dynasty (1644–1911) was founded after the fall of the Ming, the last Han Chinese dynasty, by the Manchus. The Manchus were formerly known as the
Jurchens. When Beijing was captured by Li Zicheng's peasant rebels in 1644, the Chongzhen Emperor, the last Ming emperor, committed suicide. The Manchus then
allied with former Ming general Wu Sangui and seized control of Beijing, which became the new capital of the Qing dynasty. The Mancus adopted the Confucian
norms of traditional Chinese government in their rule of China proper. Schoppa, the editor of The Columbia Guide to Modern Chinese History argues, "A date
around 1780 as the beginning of modern China is thus closer to what we know today as historical 'reality'. It also allows us to have a better baseline to
understand the precipitous decline of the Chinese polity in the nineteenth and twentieth centuries."
</item 67>

<item 68>
Huang (surname)
Huang or Hwang or Hoang Chinese character representing Huang Romanization Huáng (Mandarin) Hwang (Korean) Huỳnh or Hoàng (Vietnamese) Oey or Ung (Hokkien and
Teochew) Uy (Hokkien: Philippines) Ooi or Hûin (Hakka) Waan (Shanghainese) Wong (Cantonese) Wee (Hainanese) OENG or EUNG (Cambodia) Language (s) Chinese Origin
Region of origin China Meaning Huang Kingdom or Yellow
</item 68>

<item 69>
Mormonism
Mormonism is the predominant religious tradition of the Latter Day Saint movement of Restorationist Christianity. Joseph Smith founded the movement in Western
New York in the 1820s. During the 1830s and 1840s, it distinguished itself from traditional Protestantism. Mormonism represents the faith taught by Smith in the
1840s. After he was killed in 1844, most Mormons followed Brigham Young on his westward journey to the area that became the Utah Territory, calling themselves
The Church of Jesus Christ of Latter - day Saints (LDS Church). Other sects include Mormon fundamentalism, which seeks to maintain practices and doctrines such
as polygamy, and various other small independent denominations. The second - largest Latter Day Saint denomination, the Reorganized Church of Jesus Christ of
Latter - day Saints, since 2001 called the Community of Christ, does not describe itself as ``Mormon '', but instead follows a Trinitarian Christian
restorationist theology, and also considers itself Restorationist in terms of Latter Day Saint doctrine.
</item 69>

<item 70>
Nanjing
Nanjing ( listen; Chinese: 南京, "Southern Capital") is the city situated in the heartland of lower Yangtze River region in China, which has long been a major
centre of culture, education, research, politics, economy, transport networks and tourism. It is the capital city of Jiangsu province of People's Republic of
China and the second largest city in East China, with a total population of 8,216,100, and legally the capital of Republic of China which lost the mainland
during the civil war. The city whose name means "Southern Capital" has a prominent place in Chinese history and culture, having served as the capitals of
various Chinese dynasties, kingdoms and republican governments dating from the 3rd century AD to 1949. Prior to the advent of pinyin romanization, Nanjing's
city name was spelled as Nanking or Nankin.
</item 70>

<item 71>
Christian
According to a 2011 Pew Research Center survey, there were 2.2 billion Christians around the world in 2010, up from about 600 million in 1910. By 2050, the
Christian population is expected to exceed 3 billion. According to a 2012 Pew Research Center survey Christianity will remain the world's largest religion in
2050, if current trends continue.
</item 71>

<item 72>
Norfolk Island
Twenty four percent had no religion, and seven percent did not indicate a religion. Typical ordinary congregations in any church do not exceed 30 local
residents as of 2010[update]. The three older denominations have good facilities. Ministers are usually short-term visitors.
</item 72>

<item 73>
Sino-Tibetan relations during the Ming dynasty
In his usurpation of the throne from the Jianwen Emperor (r. 1398–1402), the Yongle Emperor was aided by the Buddhist monk Yao Guangxiao, and like his father,
the Hongwu Emperor, the Yongle Emperor was "well-disposed towards Buddhism", claims Rossabi. On March 10, 1403, the Yongle Emperor invited Deshin Shekpa, 5th
Karmapa Lama (1384–1415), to his court, even though the fourth Karmapa had rejected the invitation of the Hongwu Emperor. A Tibetan translation in the 16th
century preserves the letter of the Yongle Emperor, which the Association for Asian Studies notes is polite and complimentary towards the Karmapa. The letter of
invitation reads,
</item 73>

<item 74>
Zhejiang
Islam arrived 1,400 years ago in Zhejiang. Today Islam is practiced by a small number of people including virtually all the Hui Chinese living in Zhejiang.
Another religion present in the province is She shamanism (practiced by She ethnic minority).
</item 74>

<item 75>
Huguenots
The first Huguenots to leave France sought freedom from persecution in Switzerland and the Netherlands.[citation needed] A group of Huguenots was part of the
French colonisers who arrived in Brazil in 1555 to found France Antarctique. A couple of ships with around 500 people arrived at the Guanabara Bay, present-day
Rio de Janeiro, and settled in a small island. A fort, named Fort Coligny, was built to protect them from attack from the Portuguese troops and Brazilian Native
Americans. It was an attempt to establish a French colony in South America. The fort was destroyed in 1560 by the Portuguese, who captured part of the
Huguenots. The Portuguese threatened the prisoners with death if they did not convert to Catholicism. The Huguenots of Guanabara, as they are now known,
produced a declaration of faith to express their beliefs to the Portuguese. This was their death sentence. This document, the Guanabara Confession of Faith,
became the first Protestant confession of faith in the whole of the Americas.[citation needed]
</item 75>

<item 76>
Qing dynasty
Han Chinese Banners were made up of Han Chinese who defected to the Qing up to 1644 and joined the Eight Banners, giving them social and legal privileges in
addition to being acculturated to Manchu culture. So many Han defected to the Qing and swelled the ranks of the Eight Banners that ethnic Manchus became a
minority, making up only 16% in 1648, with Han Bannermen dominating at 75% and Mongol Bannermen making up the rest. This multi-ethnic force in which Manchus
were only a minority conquered China for the Qing.
</item 76>

<item 77>
Sino-Tibetan relations during the Ming dynasty
Throughout the following month, the Yongle Emperor and his court showered the Karmapa with presents. At Linggu Temple in Nanjing, he presided over the religious
ceremonies for the Yongle Emperor's deceased parents, while twenty-two days of his stay were marked by religious miracles that were recorded in five languages
on a gigantic scroll that bore the Emperor's seal. During his stay in Nanjing, Deshin Shekpa was bestowed the title "Great Treasure Prince of Dharma" by the
Yongle Emperor. Elliot Sperling asserts that the Yongle Emperor, in bestowing Deshin Shekpa with the title of "King" and praising his mystical abilities and
miracles, was trying to build an alliance with the Karmapa as the Mongols had with the Sakya lamas, but Deshin Shekpa rejected the Yongle Emperor's offer. In
fact, this was the same title that Kublai Khan had offered the Sakya Phagpa lama, but Deshin Shekpa persuaded the Yongle Emperor to grant the title to religious
leaders of other Tibetan Buddhist sects.
</item 77>

<item 78>
Mission San Juan Capistrano
Founding priest (s) Fermín Lasuén (1st) Father Presidente Junípero Serra and Gregório Amúrrio (2nd) Founding Order Seventh Military district First Native tribe
(s) Spanish name (s) Acjachemen Juaneño Native place name (s) Quanís Savit, Sajavit Baptisms 4,340 Confirmations 1,182 Marriages 1,153 Burials 3,126 Neophyte
population 900 Secularized 1833 Returned to the Church 1865 Governing body Roman Catholic Diocese of Orange Current use Chapel / Museum U.S. National Register
of Historic Places Designated September 3, 1971 Reference no. 71000170 California Historical Landmark Reference no. # 200 Website http://www.missionsjc.com
</item 78>

<item 79>
Sino-Tibetan relations during the Ming dynasty
In 1368, a Han Chinese revolt known as the Red Turban Rebellion toppled the Mongol Yuan dynasty in China. Zhu Yuanzhang then established the Ming dynasty,
ruling as the Hongwu Emperor (r. 1368–1398). It is not clear how much the early Ming court understood the civil war going on in Tibet between rival religious
sects, but the first emperor was anxious to avoid the same trouble that Tibet had caused for the Tang dynasty. Instead of recognizing the Phagmodru ruler, the
Hongwu Emperor sided with the Karmapa of the nearer Kham region and southeastern Tibet, sending envoys out in the winter of 1372–1373 to ask the Yuan
officeholders to renew their titles for the new Ming court.
</item 79>

<item 80>
Geology
Some modern scholars, such as Fielding H. Garrison, are of the opinion that the origin of the science of geology can be traced to Persia after the Muslim
conquests had come to an end. Abu al-Rayhan al-Biruni (973–1048 CE) was one of the earliest Persian geologists, whose works included the earliest writings on
the geology of India, hypothesizing that the Indian subcontinent was once a sea. Drawing from Greek and Indian scientific literature that were not destroyed by
the Muslim conquests, the Persian scholar Ibn Sina (Avicenna, 981–1037) proposed detailed explanations for the formation of mountains, the origin of
earthquakes, and other topics central to modern geology, which provided an essential foundation for the later development of the science. In China, the polymath
Shen Kuo (1031–1095) formulated a hypothesis for the process of land formation: based on his observation of fossil animal shells in a geological stratum in a
mountain hundreds of miles from the ocean, he inferred that the land was formed by erosion of the mountains and by deposition of silt.
</item 80>

<item 81>
Nigeria
According to a 2001 report from The World Factbook by CIA, about 50% of Nigeria's population is Muslim, 40% are Christians and 10% adhere to local religions.
But in some recent report, the Christian population is now sightly larger than the Muslim population. An 18 December 2012 report on religion and public life by
the Pew Research Center stated that in 2010, 49.3 percent of Nigeria's population was Christian, 48.8 percent was Muslim, and 1.9 percent were followers of
indigenous and other religions, or unaffiliated. Additionally, the 2010s census of Association of Religion Data Archives has reported that 46.5 percent of the
total population is Christian, slightly bigger than the Muslim population of 45.5 percent, and that 7.7 percent are members of other religious groups.
</item 81>

<item 82>
Hokkien
Hokkien /hɒˈkiɛn/ (traditional Chinese: 福建話; simplified Chinese: 福建话; pinyin: Fújiànhuà; Pe̍h-ōe-jī: Hok-kiàn oē) or Quanzhang (Quanzhou–Zhangzhou /
Chinchew–Changchew; BP: Zuánziū–Ziāngziū) is a group of mutually intelligible Min Nan Chinese dialects spoken throughout Southeast Asia, Taiwan, and by many
other overseas Chinese. Hokkien originated from a dialect in southern Fujian. It is closely related to the Teochew, though mutual comprehension is difficult,
and is somewhat more distantly related to Hainanese. Besides Hokkien, there are also other Min and Hakka dialects in Fujian province, most of which are not
mutually intelligible with Hokkien.
</item 82>

<item 83>
History of Beijing
The city of Beijing has a long and rich history that dates back over 3,000 years. Prior to the unification of China by the First Emperor in 221 BC, Beijing had
been for centuries the capital of the ancient states of Ji and Yan. During the first millennia of imperial rule, Beijing was a provincial city in northern
China. Its stature grew in the 10th to the 13th centuries when the nomadic Khitan and forest - dwelling Jurchen peoples from beyond the Great Wall expanded
southward and made the city a capital of their dynasties, the Liao and Jin. When Kublai Khan made Dadu the capital of the Mongol - led Yuan dynasty (1279 --
1368), all of China was ruled from Beijing for the first time.
</item 83>

<item 84>
Southeast Asia
Islam is the most widely practised religion in Southeast Asia, numbering approximately 240 million adherents which translate to about 40% of the entire
population, with majorities in Indonesia, Brunei, Malaysia and in Southern Philippines with Indonesia as the largest and most populated Muslim country around
the world. Countries in Southeast Asia practice many different religions. Buddhism is predominant in Thailand, Cambodia, Laos, Burma, Vietnam and Singapore.
Ancestor worship and Confucianism are also widely practised in Vietnam and Singapore. Christianity is predominant in the Philippines, eastern Indonesia, East
Malaysia and East Timor. The Philippines has the largest Roman Catholic population in Asia. East Timor is also predominantly Roman Catholic due to a history of
Portuguese rule.
</item 84>

<item 85>
Nigeria
Nigeria is a religiously diverse society, with Islam and Christianity being the most widely professed religions. Nigerians are nearly equally divided into
Christians and Muslims, with a tiny minority of adherents of Animism and other religions. According to one recent estimate, over 40% of Nigeria's population
adheres to Islam (mainly Sunni, other branches are also present). Christianity is practised by 58% of the population (among them 74% are Protestant, 25% Roman
Catholic, 1% other Christian). Adherents of Animism and other religions collectively represent 1.4% of the population.
</item 85>

<item 86>
Hong Liangji
Hong Liangji (, 1746–1809), courtesy names Junzhi (君直) and Zhicun (稚存), was a Chinese scholar, statesman, political theorist, and philosopher. He was most
famous for his critical essay to the Jiaqing Emperor, which resulted in his banishment to Yili in Xinjiang. In modern times, he is best remembered for his essay
"Zhi Ping Pian" (, "On Governance and Well-being of the Empire") on population growth and its sociopolitical consequence, in which he raised many of the same
issues that were raised by Malthus writing during the same period in England.
</item 86>

<item 87>
Zhejiang
The Song dynasty reëstablished unity around 960. Under the Song, the prosperity of South China began to overtake that of North China. After the north was lost
to the Jurchen Jin dynasty in 1127 following the Jingkang Incident, Hangzhou became the capital of the Southern Song under the name Lin'an. Renowned for its
prosperity and beauty, it may have been the largest city in the world at the time. From then on, north Zhejiang and neighboring south Jiangsu have been
synonymous with luxury and opulence in Chinese culture. The Mongol conquest and the establishment of the Yuan dynasty in 1279 ended Hangzhou's political clout,
but its economy continued to prosper. Marco Polo visited the city, which he called "Kinsay" (after the Chinese Jingshi, meaning "Capital City") claiming it was
"the finest and noblest city in the world".
</item 87>

<item 88>
Zhejiang
Catholicism arrived 400 years ago in the province and Protestantism 150 years ago. Zhejiang is one of the provinces of China with the largest concentrations of
Protestants, especially notable in the city of Wenzhou. In 1999 Zhejiang's Protestant population comprised 2.8% of the provincial population, a small percentage
but higher than the national average.
</item 88>

<item 89>
Nanjing
Over two centuries after the removal of the capital to Beijing, Nanjing was destined to become the capital of a Ming emperor one more time. After the fall of
Beijing to Li Zicheng's rebel forces and then to the Manchu-led Qing dynasty in the spring of 1644, the Ming prince Zhu Yousong was enthroned in Nanjing in June
1644 as the Hongguang Emperor. His short reign was described by later historians as the first reign of the so-called Southern Ming dynasty.
</item 89>

<item 90>
Myanmar
According to Pew Research, 7% of the population identifies as Christian; 4% as Muslim; 1% follows traditional animistic beliefs; and 2% follow other religions,
including Mahayana Buddhism, Hinduism, and East Asian religions. However, according to a US State Department's 2010 international religious freedom report,
official statistics are alleged to underestimate the non-Buddhist population. Independent researchers put the Muslim population at 6 to 10% of the
population[citation needed]. Jehovah's Witnesses have been present since 1914 and have about 80 congregations around the country and a branch office in Yangon
publishing in 16 languages. A tiny Jewish community in Rangoon had a synagogue but no resident rabbi to conduct services.
</item 90>

<item 91>
Black Death
The plague disease, caused by Yersinia pestis, is enzootic (commonly present) in populations of fleas carried by ground rodents, including marmots, in various
areas including Central Asia, Kurdistan, Western Asia, Northern India and Uganda. Due to climate change in Asia, rodents began to flee the dried out grasslands
to more populated areas, spreading the disease. Nestorian graves dating to 1338 -- 1339 near Lake Issyk Kul in Kyrgyzstan have inscriptions referring to plague
and are thought by many epidemiologists to mark the outbreak of the epidemic, from which it could easily have spread to China and India. In October 2010,
medical geneticists suggested that all three of the great waves of the plague originated in China. In China, the 13th - century Mongol conquest caused a decline
in farming and trading. However, economic recovery had been observed at the beginning of the 14th century. In the 1330s, a large number of natural disasters and
plagues led to widespread famine, starting in 1331, with a deadly plague arriving soon after.
</item 91>

<item 92>
Zhejiang
Zhejiang is mountainous and has therefore fostered the development of many distinct local cultures. Linguistically speaking, Zhejiang is extremely diverse. Most
inhabitants of Zhejiang speak Wu, but the Wu dialects are very diverse, especially in the south, where one valley may speak a dialect completely unintelligible
to the next valley a few kilometers away. Other varieties of Chinese are spoken as well, mostly along the borders; Mandarin and Huizhou dialects are spoken on
the border with Anhui, while Min dialects are spoken on the border with Fujian. (See Hangzhou dialect, Shaoxing dialect, Ningbo dialect, Wenzhou dialect,
Taizhou dialect, Jinhua dialect, and Quzhou dialect for more information).
</item 92>

<item 93>
Tang dynasty
Zhu Wen, originally a salt smuggler who had served under the rebel Huang Chao, surrendered to Tang forces. By helping to defeat Huang, he was renamed Zhu
Quanzhong and granted a series of rapid military promotions to military governor of Xuanwu Circuit. Zhu later conquered many circuits and became the most
powerful warlord. In 903 he controlled the imperial court and forced Emperor Zhaozong of Tang moved the capital to Luoyang, preparing to take the throne
himself. In 904 Zhu assassinated Emperor Zhaozong to replace him with the emperor's young son Emperor Ai of Tang. In 905 Zhu executed 9 brothers of Emperor Ai
as well as many officials and Empress Dowager He. In 907 the Tang dynasty was ended when Zhu deposed the Emperor Ai and took the throne for himself (known
posthumously as Emperor Taizu of Later Liang). He established the Later Liang, which inaugurated the Five Dynasties and Ten Kingdoms period. A year later Zhu
had the deposed Emperor Ai poisoned to death.
</item 93>

<item 94>
Abrahamic religions
The Abrahamic religions, also referred to collectively as Abrahamism, are a group of Semitic - originated religious communities of faith that claim descent from
the practices of the ancient Israelites and the worship of the God of Abraham. The term derives from a figure from the Bible known as Abraham. Abrahamic
religion was able to spread globally through Christianity being adopted by the Roman Empire in the 4th century and the Islamic Empire from the 7th century
onward. As a consequence, today the Abrahamic religions are one of the major divisions in comparative religion (along with Indian, Iranian, and East Asian
religions). Judaism, Christianity, and Islam are the largest Abrahamic religions in terms of numbers of adherents.
</item 94>

<item 95>
2011 Census of India
The religious data on India Census 2011 was released by the Government of India on 25 August 2015. Hindus are 79.8% (966.3 million), while Muslims are 14.23%
(172.2 million) in India. and Christians are 2.30% (28.7 million). According to the 2011 Census of India, there are 57,264 Parsis in India. For the first time,
a ``No religion ''category was added in the 2011 census. 2.87 million were classified as people belonging to`` No Religion'' in India in the 2011 census 0.24%
of India's population of 1.21 billion. Given below is the decade - by - decade religious composition of India until the 2011 census. There are six religions in
India that have been awarded ``National Minority ''status - Muslims, Christians, Sikhs, Jains, Buddhists and Parsis. Sunnis, Shias, Bohras, Agakhanis and
Ahmadiyyas were identified as sects of Islam in India.
</item 95>

<item 96>
Islam in India
Islam (Arabic: الإسلام) is the second-largest religion in India, with 14.2% of the country's population or approx. 200 million people identifying as adherents
of Islam (2018 estimate). It makes India the country with the largest Muslim population outside Muslim-majority countries. The majority of Indian Muslims belong
to the Sunni sect of Islam. The religion first arrived at the western coast of India when Arab traders as early as the 7th century CE came to coastal Malabar
and Konkan-Gujarat. Cheraman Juma Mosque in Kerala is thought to be the first mosque in India, built in 629 CE by Malik Deenar. Following an expedition by the
governor of Bahrain to Bharuch in the 7th century CE, immigrant Arab and Persian trading communities from South Arabia and the Persian Gulf began settling in
coastal Gujarat. Ismaili Shia Islam was introduced to Gujarat in the second half of the 11th century, when Fatimid Imam Al-Mustansir Billah sent missionaries to
Gujarat in 467 AH/1073 CE.
</item 96>

<item 97>
Germany
Most of the Muslims are Sunnis and Alevites from Turkey, but there are a small number of Shi'ites, Ahmadiyyas and other denominations.Other religions comprising
less than one per cent of Germany's population are Buddhism with 270,000 adherents, Judaism with 200,000 adherents, and Hinduism with some 100,000 adherents.
All other religious communities in Germany have fewer than 50,000 adherents each.
</item 97>

<item 98>
History of the Ming dynasty
After lying dormant and dilapidated for decades, the Grand Canal was restored under the Yongle Emperor's rule from 1411 -- 1415. The impetus for restoring the
canal was to solve the perennial problem of shipping grain north to Beijing. Shipping the annual 4,000,000 shi (one shi is equal to 107 liters) was made
difficult with an inefficient system of shipping grain through the East China Sea or by several different inland canals that necessitated the transferring of
grain onto several different barge types in the process, including shallow and deep - water barges. William Atwell quotes Ming dynasty sources that state the
amount of collected tax grain was actually 30 million shi (93 million bushels), much larger than what Brook notes. The Yongle Emperor commissioned some 165,000
workers to dredge the canal bed in western Shandong and built a series of fifteen canal locks. The reopening of the Grand Canal had implications for Nanjing as
well, as it was surpassed by the well - positioned city of Suzhou as the paramount commercial center of China.
</item 98>

<item 99>
Qing dynasty
Early during the Taiping Rebellion, Qing forces suffered a series of disastrous defeats culminating in the loss of the regional capital city of Nanjing in 1853.
Shortly thereafter, a Taiping expeditionary force penetrated as far north as the suburbs of Tianjin, the imperial heartlands. In desperation the Qing court
ordered a Chinese official, Zeng Guofan, to organize regional and village militias into an emergency army called tuanlian. Zeng Guofan's strategy was to rely on
local gentry to raise a new type of military organization from those provinces that the Taiping rebels directly threatened. This new force became known as the
Xiang Army, named after the Hunan region where it was raised. The Xiang Army was a hybrid of local militia and a standing army. It was given professional
training, but was paid for out of regional coffers and funds its commanders — mostly members of the Chinese gentry — could muster. The Xiang Army and its
successor, the Huai Army, created by Zeng Guofan's colleague and mentee Li Hongzhang, were collectively called the "Yong Ying" (Brave Camp).
</item 99>

<item 100>
Nanjing
The area around Nanjing is called Hsiajiang (下江, Downstream River) region, with Jianghuai (江淮) stressing northern part and Jiangzhe (江浙) stressing southern
part. The region is also known as Dongnan (東南, South East, the Southeast) and Jiangnan (江南, River South, south of Yangtze).
</item 100>
=== END ITEM id=cda0d6e7fab4da4e ===
