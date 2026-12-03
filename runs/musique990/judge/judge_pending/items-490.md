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

=== ITEM id=194c59b1c3ad23ec ===
Gold sentences and facts:
Sentence 0: According to a 2001 report from The World Factbook by CIA, about 50% of Nigeria's population is Muslim, 40% are Christians and 10% adhere to local religions. But in some recent report, the Christian population is now sightly larger than the Muslim population. An 18 December 2012 report on religion and public life by the Pew Research Center stated that in 2010, 49.3 percent of Nigeria's population was Christian, 48.8 percent was Muslim, and 1.9 percent were followers of indigenous and other religions, or unaffiliated. Additionally, the 2010s census of Association of Religion Data Archives has reported that 46.5 percent of the total population is Christian, slightly bigger than the Muslim population of 45.5 percent, and that 7.7 percent are members of other religious groups.
  Fact 0.0: According to a 2001 report from The World Factbook by CIA, about 50% of Nigeria's population is Muslim.
  Fact 0.1: According to the 2001 CIA World Factbook, about 40% of Nigeria's population is Christian.
  Fact 0.2: According to the 2001 CIA World Factbook, about 10% of Nigeria's population adheres to local religions.
  Fact 0.3: Some recent reports say the Christian population of Nigeria is now slightly larger than the Muslim population.
  Fact 0.4: An 18 December 2012 report by the Pew Research Center on religion and public life stated that in 2010, 49.3 percent of Nigeria's population was Christian.
  Fact 0.5: The 2012 Pew Research Center report stated that in 2010, 48.8 percent of Nigeria's population was Muslim.
  Fact 0.6: The 2012 Pew Research Center report stated that in 2010, 1.9 percent of Nigeria's population were followers of indigenous and other religions, or unaffiliated.
  Fact 0.7: The 2010s census of the Association of Religion Data Archives reported that 46.5 percent of Nigeria's total population is Christian.
  Fact 0.8: The 2010s census of the Association of Religion Data Archives reported that the Christian population is slightly bigger than the Muslim population of 45.5 percent.
  Fact 0.9: The 2010s census of the Association of Religion Data Archives reported that 7.7 percent of the population are members of other religious groups.
Sentence 1: In the 12th century CE the Andalusian Muslim philosopher and novelist Abu Bakr Ibn Tufail (known as "Abubacer" or "Ebn Tophail" in the West) included the theory of tabula rasa as a thought experiment in his Arabic philosophical novel, Hayy ibn Yaqdhan in which he depicted the development of the mind of a feral child "from a tabula rasa to that of an adult, in complete isolation from society" on a desert island, through experience alone. The Latin translation of his philosophical novel, entitled Philosophus Autodidactus, published by Edward Pococke the Younger in 1671, had an influence on John Locke's formulation of tabula rasa in An Essay Concerning Human Understanding.
  Fact 1.0: Abu Bakr Ibn Tufail was an Andalusian Muslim philosopher and novelist in the 12th century CE.
  Fact 1.1: Abu Bakr Ibn Tufail is known as 'Abubacer' or 'Ebn Tophail' in the West.
  Fact 1.2: Abu Bakr Ibn Tufail included the theory of tabula rasa as a thought experiment in his Arabic philosophical novel, Hayy ibn Yaqdhan.
  Fact 1.3: Hayy ibn Yaqdhan depicts the development of the mind of a feral child from a tabula rasa to that of an adult.
  Fact 1.4: In Hayy ibn Yaqdhan, the feral child develops in complete isolation from society, on a desert island, through experience alone.
  Fact 1.5: The Latin translation of Hayy ibn Yaqdhan is entitled Philosophus Autodidactus.
  Fact 1.6: Philosophus Autodidactus was published by Edward Pococke the Younger in 1671.
  Fact 1.7: Philosophus Autodidactus had an influence on John Locke's formulation of tabula rasa.
  Fact 1.8: John Locke formulated tabula rasa in An Essay Concerning Human Understanding.

Retrieved items:
<item 1>
Myanmar
According to Pew Research, 7% of the population identifies as Christian; 4% as Muslim; 1% follows traditional animistic beliefs; and 2% follow other religions,
including Mahayana Buddhism, Hinduism, and East Asian religions. However, according to a US State Department's 2010 international religious freedom report,
official statistics are alleged to underestimate the non-Buddhist population. Independent researchers put the Muslim population at 6 to 10% of the
population[citation needed]. Jehovah's Witnesses have been present since 1914 and have about 80 congregations around the country and a branch office in Yangon
publishing in 16 languages. A tiny Jewish community in Rangoon had a synagogue but no resident rabbi to conduct services.
</item 1>

<item 2>
Germany
Most of the Muslims are Sunnis and Alevites from Turkey, but there are a small number of Shi'ites, Ahmadiyyas and other denominations.Other religions comprising
less than one per cent of Germany's population are Buddhism with 270,000 adherents, Judaism with 200,000 adherents, and Hinduism with some 100,000 adherents.
All other religious communities in Germany have fewer than 50,000 adherents each.
</item 2>

<item 3>
Hinduism in India
Hinduism is the largest religion in India, with 81.2% of the population identifying themselves as Hindus, that accounts for 1.2 billion Hindus in India as of
National Census of India, while 12.2% of the population follow Islam and the remaining 6.6% adhere to other religions (such as Christianity, Sikhism, Buddhism,
Jainism, various indigenous ethnically - bound faiths, Atheism and Irreligion). The vast majority of Hindus in India belong to Shaivite and Vaishnavite
denominations. India is one of the three countries in the world (Nepal and Mauritius being the other two) where Hinduism is the majority.
</item 3>

<item 4>
Islam by country
About 15% of Muslims reside in Sub-Saharan Africa, and sizeable Muslim communities are also found in the Americas, China, Russia, and Europe.Western Europe
hosts many Muslim immigrant communities where Islam is the second-largest religion after Christianity, where it represents 6% of the total population or 24
million people. Converts and immigrant communities are found in almost every part of the world.
</item 4>

<item 5>
New Zealand
Christianity is the predominant religion in New Zealand, although its society is among the most secular in the world. In the 2013 census, 55.0% of the
population identified with one or more religions, including 49.0% identifying as Christians. Another 41.9% indicated that they had no religion. The main
Christian denominations are, by number of adherents, Roman Catholicism (12.6%), Anglicanism (11.8%), Presbyterianism (8.5%) and "Christian not further defined"
(i.e. people identifying as Christian but not stating the denomination, 5.5%). The Māori-based Ringatū and Rātana religions (1.4%) are also Christian in origin.
Immigration and demographic change in recent decades has contributed to the growth of minority religions, such as Hinduism (2.1%), Buddhism (1.5%), Islam (1.2%)
and Sikhism (0.5%). The Auckland Region exhibited the greatest religious diversity.
</item 5>

<item 6>
Eritrea
According to recent estimates, 50% of the population adheres to Christianity, Islam 48%, while 2% of the population follows other religions including
traditional African religion and animism. According to a study made by Pew Research Center, 63% adheres to Christianity and 36% adheres to Islam. Since May
2002, the government of Eritrea has officially recognized the Eritrean Orthodox Tewahedo Church (Oriental Orthodox), Sunni Islam, the Eritrean Catholic Church
(a Metropolitanate sui juris) and the Evangelical Lutheran church. All other faiths and denominations are required to undergo a registration process. Among
other things, the government's registration system requires religious groups to submit personal information on their membership to be allowed to worship.
</item 6>

<item 7>
Egypt
The Pew Forum on Religion & Public Life ranks Egypt as the fifth worst country in the world for religious freedom. The United States Commission on International
Religious Freedom, a bipartisan independent agency of the US government, has placed Egypt on its watch list of countries that require close monitoring due to
the nature and extent of violations of religious freedom engaged in or tolerated by the government. According to a 2010 Pew Global Attitudes survey, 84% of
Egyptians polled supported the death penalty for those who leave Islam; 77% supported whippings and cutting off of hands for theft and robbery; and 82% support
stoning a person who commits adultery.
</item 7>

<item 8>
Egypt
Although Egypt was a majority Christian country before the 7th Century, after Islam arrived, the country was slowly Islamified to become a majority Muslim
country. Egypt emerged as a centre of politics and culture in the Muslim world. Under Anwar Sadat, Islam became the official state religion and Sharia the main
source of law. It is estimated that 15 million Egyptians follow Native Sufi orders, with the Sufi leadership asserting that the numbers are much greater as many
Egyptian Sufis are not officially registered with a Sufi order.
</item 8>

<item 9>
Christian
As of the early 21st century, Christianity has approximately 2.4 billion adherents. The faith represents about a third of the world's population and is the
largest religion in the world. Christians have composed about 33 percent of the world's population for around 100 years. The largest Christian denomination is
the Roman Catholic Church, with 1.17 billion adherents, representing half of all Christians.
</item 9>

<item 10>
Germany
In 2011, 33% of Germans were not members of officially recognised religious associations with special status. Irreligion in Germany is strongest in the former
East Germany, which used to be predominantly Protestant before state atheism, and major metropolitan areas.A 2017 estimate even shows that 37.0% of the German
population were nonconfessional.Islam is the second largest religion in the country. In the 2011 census, 1.9% of the census population (1.52 million people)
gave their religion as Islam, but this figure is deemed unreliable because a disproportionate number of adherents of this religion (and other religions, such as
Judaism) are likely to have made use of their right not to answer the question. Figures from Religionswissenschaftlicher Medien- und Informationsdienst suggest
a figure of 4.4 to 4.7 million (around 5.5% of the population) in 2015. A study conducted by the Federal Office for Migration and Refugees found that between
2011 and 2015 the Muslim population rose by 1.2 million people, mostly due to immigration.
</item 10>

<item 11>
Nigeria
Nigeria is often referred to as the "Giant of Africa", owing to its large population and economy. With approximately 182 million inhabitants, Nigeria is the
most populous country in Africa and the seventh most populous country in the world. Nigeria has one of the largest populations of youth in the world. The
country is viewed as a multinational state, as it is inhabited by over 500 ethnic groups, of which the three largest are the Hausa, Igbo and Yoruba; these
ethnic groups speak over 500 different languages, and are identified with wide variety of cultures. The official language is English. Nigeria is divided roughly
in half between Christians, who live mostly in the southern part of the country, and Muslims in the northern part. A minority of the population practise
religions indigenous to Nigeria, such as those native to Igbo and Yoruba peoples.
</item 11>

<item 12>
Culture of India
According to the 2011 census, 79.8% of the population of India practice Hinduism. Islam (14.2%), Christianity (2.3%), Sikhism (1.7%), Buddhism (0.7%) and
Jainism (0.4%) are the other major religions followed by the people of India. Many tribal religions, such as Sarnaism, are found in India, though these have
been affected by major religions such as Hinduism, Buddhism, Islam and Christianity. Jainism, Zoroastrianism, Judaism, and the Bahá'í Faith are also influential
but their numbers are smaller. Atheism and agnostics also have visible influence in India, along with a self-ascribed tolerance to other faiths. According to a
study conducted by the Pew Research Centre, India will have world's largest populations of Hindus and Muslims by 2050. India is expected to have about 311
million Muslims making up around 19–20% of the population and yet about 1.3 billion Hindus are projected to live in India comprising around 76% of the
population.
</item 12>

<item 13>
States of Nigeria
Date Events Map 1960 - 1963 At the time of independence in 1960, Nigeria was a Federal State of three Regions: Northern, Western, and Eastern. Additionally,
provinces, which were a legacy of colonial times, remained extant until they were abolished in 1976. 1963 - 1967 In 1963, two provinces were detached from the
Western Region to form the new Mid-Western Region. 1967 - 1976 In 1967, the regions were replaced by 12 states due to a military decree; only the former
Mid-Western Region escaped division, and formed a single state following the restructuring. From 1967 to 1970 the areas of Mid-Western State and the Eastern
Region attempted to secede, as a nation called Biafra during the Nigerian civil war. 1976 - 1987 In 1976, seven new states were created, making 19 altogether.
1987 - 1991 During this period, there were 21 states and later, Abuja, the Federal Capital Territory. 1991 - 1996 During this period, there were 30 states and
the Federal Capital Territory.
</item 13>

<item 14>
Nigeria
Nigeria is a religiously diverse society, with Islam and Christianity being the most widely professed religions. Nigerians are nearly equally divided into
Christians and Muslims, with a tiny minority of adherents of Animism and other religions. According to one recent estimate, over 40% of Nigeria's population
adheres to Islam (mainly Sunni, other branches are also present). Christianity is practised by 58% of the population (among them 74% are Protestant, 25% Roman
Catholic, 1% other Christian). Adherents of Animism and other religions collectively represent 1.4% of the population.
</item 14>

<item 15>
2011 Census of India
As per 2011 census, six major faiths - Hindus, Muslims, Christians, Sikhs, Buddhists, Jains make up over 99.4% of India's 1.21 billion population, while`` other
religions, persuasions'' (ORP) count is 8.2 million. Among the ORP faiths, six faiths - 4.957 million - strong Sarnaism, 1.026 million - strong Gond, 506,000 -
strong Sari, Donyi - Polo (302,000) in Arunachal Pradesh, Sanamahism (222,000) in Manipur, Khasi (138,000) in Meghalaya dominate. Maharashtra is having the
highest number of atheists in the country with 9,652 such people, followed by Kerala.
</item 15>

<item 16>
Zhejiang
Islam arrived 1,400 years ago in Zhejiang. Today Islam is practiced by a small number of people including virtually all the Hui Chinese living in Zhejiang.
Another religion present in the province is She shamanism (practiced by She ethnic minority).
</item 16>

<item 17>
Plymouth
58.1% of the population described themselves in the 2011 census return as being at least nominally Christian and 0.8% as Muslim with all other religions
represented by less than 0.5% each. The portion of people without a religion is 32.9%; above the national average of 24.7%. 7.1% did not state their religious
belief. Since the 2001 Census, the number of Christians and Jews has decreased (-16% and -7% respectively), while all other religions have increased and
non-religious people have almost doubled in number.
</item 17>

<item 18>
Africa
Africans profess a wide variety of religious beliefs, and statistics on religious affiliation are difficult to come by since they are often a sensitive topic
for governments with mixed religious populations. According to the World Book Encyclopedia, Islam is the largest religion in Africa, followed by Christianity.
According to Encyclopædia Britannica, 45% of the population are Christians, 40% are Muslims, and 10% follow traditional religions. A small number of Africans
are Hindu, Buddhist, Confucianist, Baha'i, or Jewish. There is also a minority of people in Africa who are irreligious.
</item 18>

<item 19>
Tunisia
Numerous civilizations and peoples have invaded, migrated to, or have been assimilated into the population over the millennia, with influences of population
from Phoenicians/Carthaginians, Romans, Vandals, Arabs, Spaniards, Ottoman Turks and Janissaries, and French. There was a continuing inflow of nomadic Arab
tribes from Arabia.After the Reconquista and expulsion of non-Christians and Moriscos from Spain, many Spanish Muslims and Jews also arrived. According to
Matthew Carr, "As many as eighty thousand Moriscos settled in Tunisia, most of them in and around the capital, Tunis, which still contains a quarter known as
Zuqaq al-Andalus, or Andalusia Alley."
</item 19>

<item 20>
Ottoman Empire
Until the second half of the 15th century the empire had a Christian majority, under the rule of a Muslim minority. In the late 19th century, the non-Muslim
population of the empire began to fall considerably, not only due to secession, but also because of migratory movements. The proportion of Muslims amounted to
60% in the 1820s, gradually increasing to 69% in the 1870s and then to 76% in the 1890s. By 1914, only 19.1% of the empire's population was non-Muslim, mostly
made up of Christian Greeks, Assyrians, Armenians, and Jews.
</item 20>

<item 21>
Nigeria
Nigeria is divided into thirty-six states and one Federal Capital Territory, which are further sub-divided into 774 Local Government Areas (LGAs). The plethora
of states, of which there were only three at independence, reflect the country's tumultuous history and the difficulties of managing such a heterogeneous
national entity at all levels of government. In some contexts, the states are aggregated into six geopolitical zones: North West, North East, North Central,
South East, South South, and South West.
</item 21>

<item 22>
Religion in the United States
The majority of U.S. adults self - identify as Christians, while close to a quarter claim no religious affiliation. According to a 2014 study by the Pew
Research Center, 70.6% of the adult population identified themselves as Christians, with 46.5% professing attendance at a variety of churches that could be
considered Protestant, and 20.8% professing Catholic beliefs. The same study says that other religions (including Judaism, Buddhism, Hinduism, and Islam)
collectively make up about 6% of the population. According to a 2012 survey by the Pew forum, 36% of U.S. adults state that they attend services nearly every
week or more. According to a 2016 Gallup poll, Mississippi (with 63% of its adult population described as very religious, saying that religion is important to
them and attending religious services almost every week) is the most religious state in the country, while New Hampshire (with only 20% of its adult population
described as very religious) is the least religious state.
</item 22>

<item 23>
Christian
According to 2012 Pew Research Center survey if current trends continue, Christianity will remains the world's largest religion by year 2050. By 2050, the
Christian population is expected to exceed 3 billion. While Muslims have an average of 3.1 children per woman—the highest rate of all religious groups.
Christians are second, with 2.7 children per woman. High birth rates and conversion were cited as the reason for the Christian population growths. A 2015 study
found that approximately 10.2 million Muslim converted to Christianity. Christianity is growing in Africa, Asia, Latin America, Muslim world, and Oceania.
</item 23>

<item 24>
Abu Bakr Atiku
Abu Bakr Atiku dan Shehu was born to the second wife of Usman dan Fodio in 1782. He was involved, as were all his siblings, in studies directed by his father in
Degel until the family and some followers were exiled in 1804. Like his brother Muhammed Bello and his sister Nana Asma’u, he dedicated significant part of his
early years to study and wrote poetry, history, and on Islamic studies. Many of his works of history and poetry survive and are considered key texts of the era.
</item 24>

<item 25>
Eswatini
83% of the total population adheres to Christianity, making it the most common religion in Swaziland. Anglican, Protestant and indigenous African churches,
including African Zionist, constitute the majority of the Christians (40%), followed by Roman Catholicism at 20% of the population. On 18 July 2012, Ellinah
Wamukoya, was elected Anglican Bishop of Swaziland, becoming the first woman to be a bishop in Africa. 15% of the population follows traditional religions;
other non-Christian religions practised in the country include Islam (1%), the Bahá'í Faith (0.5%), and Hinduism (0.2%). There are 14 Jewish families.
</item 25>

<item 26>
2011 Census of India
The religious data on India Census 2011 was released by the Government of India on 25 August 2015. Hindus are 79.8% (966.3 million), while Muslims are 14.23%
(172.2 million) in India. and Christians are 2.30% (28.7 million). According to the 2011 Census of India, there are 57,264 Parsis in India. For the first time,
a ``No religion ''category was added in the 2011 census. 2.87 million were classified as people belonging to`` No Religion'' in India in the 2011 census 0.24%
of India's population of 1.21 billion. Given below is the decade - by - decade religious composition of India until the 2011 census. There are six religions in
India that have been awarded ``National Minority ''status - Muslims, Christians, Sikhs, Jains, Buddhists and Parsis. Sunnis, Shias, Bohras, Agakhanis and
Ahmadiyyas were identified as sects of Islam in India.
</item 26>

<item 27>
Muslim world
More than 20% of the world's population is Muslim. Current estimates conclude that the number of Muslims in the world is around 1,5 billion. Muslims are the
majority in 49 countries, they speak hundreds of languages and come from diverse ethnic backgrounds. Major languages spoken by Muslims include Arabic, Urdu,
Bengali, Punjabi, Malay, Javanese, Sundanese, Swahili, Hausa, Fula, Berber, Tuareg, Somali, Albanian, Bosnian, Russian, Turkish, Azeri, Kazakh, Uzbek, Tatar,
Persian, Kurdish, Pashto, Balochi, Sindhi and Kashmiri, among many others.
</item 27>

<item 28>
Comoros
Sunni Islam is the dominant religion, representing as much as 99% of the population. A minority of the population of the Comoros, mostly immigrants from
metropolitan France, are Roman Catholic. Comoros is the only Muslim-majority country in Southern Africa and the second southernmost Muslim-majority territory
after the French territory of Mayotte.
</item 28>

<item 29>
Boston
According to a 2014 study by the Pew Research Center, 57% of the population of the city identified themselves as Christians, with 25% professing attendance at a
variety of churches that could be considered Protestant, and 29% professing Roman Catholic beliefs. while 33% claim no religious affiliation. The same study
says that other religions (including Judaism, Buddhism, Islam, and Hinduism) collectively make up about 10% of the population.
</item 29>

<item 30>
Islam in India
Islam (Arabic: الإسلام) is the second-largest religion in India, with 14.2% of the country's population or approx. 200 million people identifying as adherents
of Islam (2018 estimate). It makes India the country with the largest Muslim population outside Muslim-majority countries. The majority of Indian Muslims belong
to the Sunni sect of Islam. The religion first arrived at the western coast of India when Arab traders as early as the 7th century CE came to coastal Malabar
and Konkan-Gujarat. Cheraman Juma Mosque in Kerala is thought to be the first mosque in India, built in 629 CE by Malik Deenar. Following an expedition by the
governor of Bahrain to Bharuch in the 7th century CE, immigrant Arab and Persian trading communities from South Arabia and the Persian Gulf began settling in
coastal Gujarat. Ismaili Shia Islam was introduced to Gujarat in the second half of the 11th century, when Fatimid Imam Al-Mustansir Billah sent missionaries to
Gujarat in 467 AH/1073 CE.
</item 30>

<item 31>
Nigeria
Nigeria is often referred to as the ``Giant of Africa '', owing to its large population and economy. With 186 million inhabitants, Nigeria is the most populous
country in Africa and the seventh most populous country in the world. Nigeria has the third - largest youth population in the world, after India and China, with
more than 90 million of its population under age 18. The country is viewed as a multinational state as it is inhabited by over 500 ethnic groups, of which the
three largest are the Hausa, Igbo and Yoruba; these ethnic groups speak over 500 different languages and are identified with a wide variety of cultures. The
official language is English. Nigeria is divided roughly in half between Christians, who live mostly in the southern part of the country, and Muslims, who live
mostly in the north. A minority of the population practise religions indigenous to Nigeria, such as those native to the Igbo and Yoruba ethnicities.
</item 31>

<item 32>
Norfolk Island
Sixty-two percent of islanders are Christians. After the death of the first chaplain Rev G. H. Nobbs in 1884, a Methodist church was formed and in 1891 a
Seventh-day Adventist congregation led by one of Nobbs' sons. Some unhappiness with G. H. Nobbs, the more organised and formal ritual of the Church of England
service arising from the influence of the Melanesian Mission, decline in spirituality, the influence of visiting American whalers, literature sent by Christians
overseas impressed by the Pitcairn story, and the adoption of Seventh-day Adventism by the descendants of the mutineers still on Pitcairn, all contributed to
these developments. The Roman Catholic Church began work in 1957 and in the late 1990s a group left the former Methodist (then Uniting Church) and formed a
charismatic fellowship. In 2011, 34 percent of the ordinary residents identified as Anglican, 13 percent as Uniting Church, 12 percent as Roman Catholic and
three percent as Seventh-day Adventist. Nine percent were from other religions. Twenty four percent had no religion, and seven percent did not indicate a
religion.
</item 32>

<item 33>
Tunisia
That said, an important number of genetic and other historical studies point out to the predominance of the Amazighs in Tunisia. An Ottoman influence has been
particularly significant in forming the Turco-Tunisian community. Other peoples have also migrated to Tunisia during different periods of time, including West
Africans, Greeks, Romans, Phoenicians (Punics), Jews, and French settlers. By 1870 the distinction between the Arabic-speaking mass and the Turkish elite had
blurred.From the late 19th century to after World War II, Tunisia was home to large populations of French and Italians (255,000 Europeans in 1956), although
nearly all of them, along with the Jewish population, left after Tunisia became independent. The history of the Jews in Tunisia goes back some 2,000 years. In
1948 the Jewish population was an estimated 105,000, but by 2013 only about 900 remained.The first people known to history in what is now Tunisia were the
Berbers.
</item 33>

<item 34>
Switzerland
Christianity is the predominant religion of Switzerland (about 71% of resident population and 75% of Swiss citizens), divided between the Catholic Church
(38.21% of the population), the Swiss Reformed Church (26.93%), further Protestant churches (2.89%) and other Christian denominations (2.79%). There has been a
recent rise in Evangelicalism. Immigration has brought Islam (4.95%) and Eastern Orthodoxy (around 2%) as sizeable minority religions. According to a 2015 poll
by Gallup International, 12% of Swiss people self-identified as "convinced atheists."
</item 34>

<item 35>
Nigeria
According to a 2001 report from The World Factbook by CIA, about 50% of Nigeria's population is Muslim, 40% are Christians and 10% adhere to local religions.
But in some recent report, the Christian population is now sightly larger than the Muslim population. An 18 December 2012 report on religion and public life by
the Pew Research Center stated that in 2010, 49.3 percent of Nigeria's population was Christian, 48.8 percent was Muslim, and 1.9 percent were followers of
indigenous and other religions, or unaffiliated. Additionally, the 2010s census of Association of Religion Data Archives has reported that 46.5 percent of the
total population is Christian, slightly bigger than the Muslim population of 45.5 percent, and that 7.7 percent are members of other religious groups.
</item 35>

<item 36>
Christian
According to a 2011 Pew Research Center survey, there were 2.2 billion Christians around the world in 2010, up from about 600 million in 1910. By 2050, the
Christian population is expected to exceed 3 billion. According to a 2012 Pew Research Center survey Christianity will remain the world's largest religion in
2050, if current trends continue.
</item 36>

<item 37>
Protestantism
There are more than 900 million Protestants worldwide,[ad] among approximately 2.4 billion Christians.[ae] In 2010, a total of more than 800 million included
300 million in Sub-Saharan Africa, 260 million in the Americas, 140 million in Asia-Pacific region, 100 million in Europe and 2 million in Middle East-North
Africa. Protestants account for nearly forty percent of Christians worldwide and more than one tenth of the total human population. Various estimates put the
percentage of Protestants in relation to the total number of world's Christians at 33%, 36%, 36.7%, and 40%, while in relation to the world's population at
11.6% and 13%.
</item 37>

<item 38>
Muslim world
Yet another influential philosopher who had an influence on modern philosophy was Ibn Tufail. His philosophical novel, Hayy ibn Yaqdha, translated into Latin as
Philosophus Autodidactus in 1671, developed the themes of empiricism, tabula rasa, nature versus nurture, condition of possibility, materialism, and Molyneux's
problem. European scholars and writers influenced by this novel include John Locke, Gottfried Leibniz, Melchisédech Thévenot, John Wallis, Christiaan Huygens,
George Keith, Robert Barclay, the Quakers, and Samuel Hartlib.
</item 38>

<item 39>
Zhejiang
The predominant religions in Zhejiang are Chinese folk religions, Taoist traditions and Chinese Buddhism. According to surveys conducted in 2007 and 2009,
23.02% of the population believes and is involved in cults of ancestors, while 2.62% of the population identifies as Christian, decreasing from 3.92% in 2004.
The reports didn't give figures for other types of religion; 74.36% of the population may be either irreligious or involved in worship of nature deities,
Buddhism, Confucianism, Taoism, folk religious sects, and small minorities of Muslims.
</item 39>

<item 40>
Nigeria
HIV/AIDS rate in Nigeria is much lower compared to the other African nations such as Kenya or South Africa whose prevalence (percentage) rates are in the double
digits. As of 2012[update], the HIV prevalence rate among adults ages 15–49 was just 3.1 percent. As of 2014[update], Life expectancy in Nigeria is 52.62 years
on average according to CIA, and just over half the population have access to potable water and appropriate sanitation; As of 2010[update], the Infant mortality
is 8.4 deaths per 1000 live births.
</item 40>

<item 41>
History of India
At the same time it must be noted that overwhelming majority of Muslims in India are Indian natives converted to Islam. This factor also played an important
role in the synthesis of cultures.
</item 41>

<item 42>
Religion in the United States
The majority of U.S. adults self - identify as Christians, while close to a quarter claim no religious affiliation. According to a 2014 study by the Pew
Research Center, 70.6% of the adult population identified themselves as Christians, with 46.5% professing attendance at a variety of churches that could be
considered Protestant, and 20.8% professing Catholic beliefs. The same study says that other religions (including Judaism, Buddhism, Hinduism, and Islam)
collectively make up about 6% of the population. According to a 2012 survey by the Pew forum, 36% of U.S. adults state that they attend services nearly every
week or more. According to a 2016 Gallup poll, Mississippi with 63% of its adult population described as very religious (say that religion is important to them
and attend religious services almost every week) is the most religious state in the country, while New Hampshire with only 20% as very religious is the least
religious state.
</item 42>

<item 43>
Religion in the United States
The Catholic Church, 68,202,492 members The Southern Baptist Convention, 16,136,044 members The United Methodist Church, 7,679,850 members The Church of Jesus
Christ of Latter - day Saints, 6,157,238 members The Church of God in Christ, 5,499,875 members
</item 43>

<item 44>
Southeast Asia
Islam is the most widely practised religion in Southeast Asia, numbering approximately 240 million adherents which translate to about 40% of the entire
population, with majorities in Indonesia, Brunei, Malaysia and in Southern Philippines with Indonesia as the largest and most populated Muslim country around
the world. Countries in Southeast Asia practice many different religions. Buddhism is predominant in Thailand, Cambodia, Laos, Burma, Vietnam and Singapore.
Ancestor worship and Confucianism are also widely practised in Vietnam and Singapore. Christianity is predominant in the Philippines, eastern Indonesia, East
Malaysia and East Timor. The Philippines has the largest Roman Catholic population in Asia. East Timor is also predominantly Roman Catholic due to a history of
Portuguese rule.
</item 44>

<item 45>
Marshall Islands
Major religious groups in the Republic of the Marshall Islands include the United Church of Christ (formerly Congregational), with 51.5% of the population; the
Assemblies of God, 24.2%; the Roman Catholic Church, 8.4%; and The Church of Jesus Christ of Latter-day Saints (Mormons), 8.3%; Also represented are Bukot Nan
Jesus (also known as Assembly of God Part Two), 2.2%; Baptist, 1.0%; Seventh-day Adventists, 0.9%; Full Gospel, 0.7%; and the Baha'i Faith, 0.6%; Persons
without any religious affiliation account for a very small percentage of the population. There is also a small community of Ahmadiyya Muslims based in Majuro,
with the first mosque opening in the capital in September 2012.
</item 45>

<item 46>
Norfolk Island
Twenty four percent had no religion, and seven percent did not indicate a religion. Typical ordinary congregations in any church do not exceed 30 local
residents as of 2010[update]. The three older denominations have good facilities. Ministers are usually short-term visitors.
</item 46>

<item 47>
Oklahoma
Oklahoma is part of a geographical region characterized by conservative and Evangelical Christianity known as the "Bible Belt". Spanning the southern and
eastern parts of the United States, the area is known for politically and socially conservative views, even though Oklahoma has more voters registered with the
Democratic Party than with any other party. Tulsa, the state's second largest city, home to Oral Roberts University, is sometimes called the "buckle of the
Bible Belt". According to the Pew Research Center, the majority of Oklahoma's religious adherents – 85 percent – are Christian, accounting for about 80 percent
of the population. The percentage of Oklahomans affiliated with Catholicism is half of the national average, while the percentage affiliated with Evangelical
Protestantism is more than twice the national average – tied with Arkansas for the largest percentage of any state.
</item 47>

<item 48>
Protestantism
In European countries which were most profoundly influenced by the Reformation, Protestantism still remains the most practiced religion. These include the
Nordic countries and the United Kingdom. In other historical Protestant strongholds such as Germany, the Netherlands, Switzerland, Latvia, Estonia and Hungary,
it remains one of the most popular religions. Although Czech Republic was the site of one of the most significant pre-reformation movements, there are only few
Protestant adherents; mainly due to historical reasons like persecution of Protestants by the Catholic Habsburgs, restrictions during the Communist rule, and
also the ongoing secularization. Over the last several decades, religious practice has been declining as secularization has increased. According to a 2012 study
about Religiosity in the European Union in 2012 by Eurobarometer, Protestants made up 12% of the EU population. According to Pew Research Center, Protestants
constituted nearly one fifth (or 17.8%) of the continent's Christian population in 2010. Clarke and Beyer estimate that Protestants constituted 15% of all
Europeans in 2009, while Noll claims that less than 12% of them lived in Europe in 2010.
</item 48>

<item 49>
Buddhism by country
Buddhism is a religion practiced by an estimated 488 million in the world, 495 million, or 535 million people as of the 2010s, representing 9% to 10% of the
world's total population.
</item 49>

<item 50>
Abrahamic religions
The Abrahamic religions, also referred to collectively as Abrahamism, are a group of Semitic - originated religious communities of faith that claim descent from
the practices of the ancient Israelites and the worship of the God of Abraham. The term derives from a figure from the Bible known as Abraham. Abrahamic
religion was able to spread globally through Christianity being adopted by the Roman Empire in the 4th century and the Islamic Empire from the 7th century
onward. As a consequence, today the Abrahamic religions are one of the major divisions in comparative religion (along with Indian, Iranian, and East Asian
religions). Judaism, Christianity, and Islam are the largest Abrahamic religions in terms of numbers of adherents.
</item 50>
=== END ITEM id=194c59b1c3ad23ec ===
