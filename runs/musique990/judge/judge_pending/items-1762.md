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

=== ITEM id=a7f8918952dab6a4 ===
Gold sentences and facts:
Sentence 0: Nirbhay (Sanskrit:"Dauntless/Fearless") is a long range, all-weather, subsonic cruise missile designed and developed in India by the Defence Research and Development Organisation. The missile can be launched from multiple platforms and is capable of carrying conventional and nuclear warheads. It is currently under development and undergoing flight trials.
  Fact 0.0: Nirbhay means 'Dauntless/Fearless' in Sanskrit.
  Fact 0.1: Nirbhay is a long range, all-weather, subsonic cruise missile.
  Fact 0.2: Nirbhay was designed and developed in India by the Defence Research and Development Organisation.
  Fact 0.3: The Nirbhay missile can be launched from multiple platforms.
  Fact 0.4: The Nirbhay missile is capable of carrying conventional warheads.
  Fact 0.5: The Nirbhay missile is capable of carrying nuclear warheads.
  Fact 0.6: Nirbhay is currently under development.
  Fact 0.7: Nirbhay is undergoing flight trials.
Sentence 1: Hyderabad's role in the pearl trade has given it the name "City of Pearls" and up until the 18th century, the city was also the only global trading centre for large diamonds. Industrialisation began under the Nizams in the late 19th century, helped by railway expansion that connected the city with major ports. From the 1950s to the 1970s, Indian enterprises, such as Bharat Heavy Electricals Limited (BHEL), Nuclear Fuel Complex (NFC), National Mineral Development Corporation (NMDC), Bharat Electronics (BEL), Electronics Corporation of India Limited (ECIL), Defence Research and Development Organisation (DRDO), Hindustan Aeronautics Limited (HAL), Centre for Cellular and Molecular Biology (CCMB), Centre for DNA Fingerprinting and Diagnostics (CDFD), State Bank of Hyderabad (SBH) and Andhra Bank (AB) were established in the city. The city is home to Hyderabad Securities formerly known as Hyderabad Stock Exchange (HSE), and houses the regional office of the Securities and Exchange Board of India (SEBI). In 2013, the Bombay Stock Exchange (BSE) facility in Hyderabad was forecast to provide operations and transactions services to BSE-Mumbai by the end of 2014. The growth of the financial services sector has helped Hyderabad evolve from a traditional manufacturing city to a cosmopolitan industrial service centre. Since the 1990s, the growth of information technology (IT), IT-enabled services (ITES), insurance and financial institutions has expanded the service sector, and these primary economic activities have boosted the ancillary sectors of trade and commerce, transport, storage, communication, real estate and retail.
  Fact 1.0: Hyderabad's role in the pearl trade has given it the name 'City of Pearls'.
  Fact 1.1: Up until the 18th century, Hyderabad was the only global trading centre for large diamonds.
  Fact 1.2: Industrialisation in Hyderabad began under the Nizams in the late 19th century.
  Fact 1.3: Railway expansion in the late 19th century helped Hyderabad's industrialisation and connected the city with major ports.
  Fact 1.4: From the 1950s to the 1970s, Bharat Heavy Electricals Limited (BHEL) was established in Hyderabad.
  Fact 1.5: From the 1950s to the 1970s, Nuclear Fuel Complex (NFC) was established in Hyderabad.
  Fact 1.6: From the 1950s to the 1970s, National Mineral Development Corporation (NMDC) was established in Hyderabad.
  Fact 1.7: From the 1950s to the 1970s, Bharat Electronics (BEL) was established in Hyderabad.
  Fact 1.8: From the 1950s to the 1970s, Electronics Corporation of India Limited (ECIL) was established in Hyderabad.
  Fact 1.9: From the 1950s to the 1970s, Defence Research and Development Organisation (DRDO) was established in Hyderabad.
  Fact 1.10: From the 1950s to the 1970s, Hindustan Aeronautics Limited (HAL) was established in Hyderabad.
  Fact 1.11: From the 1950s to the 1970s, Centre for Cellular and Molecular Biology (CCMB) was established in Hyderabad.
  Fact 1.12: From the 1950s to the 1970s, Centre for DNA Fingerprinting and Diagnostics (CDFD) was established in Hyderabad.
  Fact 1.13: From the 1950s to the 1970s, State Bank of Hyderabad (SBH) was established in Hyderabad.
  Fact 1.14: From the 1950s to the 1970s, Andhra Bank (AB) was established in Hyderabad.
  Fact 1.15: Hyderabad Securities, formerly known as Hyderabad Stock Exchange (HSE), is in the city.
  Fact 1.16: The regional office of the Securities and Exchange Board of India (SEBI) is in Hyderabad.
  Fact 1.17: In 2013, the Bombay Stock Exchange (BSE) facility in Hyderabad was forecast to provide operations and transactions services to BSE-Mumbai by the end of 2014.
  Fact 1.18: The growth of the financial services sector has helped Hyderabad evolve from a traditional manufacturing city to a cosmopolitan industrial service centre.
  Fact 1.19: Since the 1990s, growth of information technology (IT), IT-enabled services (ITES), insurance and financial institutions has expanded the service sector.
  Fact 1.20: Since the 1990s, these primary economic activities have boosted the ancillary sectors of trade and commerce, transport, storage, communication, real estate and retail.

Retrieved items:
<item 1>
Northrop Corporation
Northrop Corporation was a leading United States aircraft manufacturer from its formation in 1939 until its 1994 merger with Grumman to form Northrop Grumman.
The company is known for its development of the flying wing design, most successfully the B-2 Spirit stealth bomber.
</item 1>

<item 2>
East India Company
During its first century of operation, the focus of the company was trade, not the building of an empire in India. Company interests turned from trade to
territory during the 18th century as the Mughal Empire declined in power and the East India Company struggled with its French counterpart, the French East India
Company (Compagnie française des Indes orientales) during the Carnatic Wars of the 1740s and 1750s. The battles of Plassey and Buxar, in which the British
defeated the Bengali powers, left the company in control of Bengal and a major military and political power in India. In the following decades it gradually
increased the extent of the territories under its control, controlling the majority of the Indian subcontinent either directly or indirectly via local puppet
rulers under the threat of force by its Presidency armies, much of which were composed of native Indian sepoys.
</item 2>

<item 3>
Modern history
The development of New Imperialism saw the conquest of nearly all eastern hemisphere territories by colonial powers. The commercial colonization of India
commenced in 1757, after the Battle of Plassey, when the Nawab of Bengal surrendered his dominions to the British East India Company, in 1765, when the Company
was granted the diwani, or the right to collect revenue, in Bengal and Bihar, or in 1772, when the Company established a capital in Calcutta, appointed its
first Governor-General, Warren Hastings, and became directly involved in governance.
</item 3>

<item 4>
Hyderabad
In 2013, the Bombay Stock Exchange (BSE) facility in Hyderabad was forecast to provide operations and transactions services to BSE-Mumbai by the end of 2014.
The growth of the financial services sector has helped Hyderabad evolve from a traditional manufacturing city to a cosmopolitan industrial service centre. Since
the 1990s, the growth of information technology (IT), IT-enabled services (ITES), insurance and financial institutions has expanded the service sector, and
these primary economic activities have boosted the ancillary sectors of trade and commerce, transport, storage, communication, real estate and retail.
</item 4>

<item 5>
Ashoka Chakra (military decoration)
1984 Yury Malyshev 1981 Cyrus Addie Pithawalla Gurunam Singh 1972 Ummed Singh Mahra # 1969 Jas Ram Singh 1965 Jia Lal Gupta 1962 Kharka Bahadur Linibu 1962 Man
Bahadur Rai 1958 Eric James Tucker # 1958 Jem Bajirao Sakpal 1957 J.R. Chitnis # 1957 P.M. Raman # 1957 Joginder Singh # 1956 Sundar Singh 1952 Suhas Biswas
1952 Bachittar Singh # 1952 Narbahadur Thapa
</item 5>

<item 6>
Reserve Bank of India
The Reserve Bank of India (RBI) is India's central banking institution, which controls the monetary policy of the Indian rupee. It commenced its operations on 1
April 1935 during the British Rule in accordance with the provisions of the Reserve Bank of India Act, 1934. The original share capital was divided into shares
of 100 each fully paid, which were initially owned entirely by private shareholders. Following India's independence on 15 August 1947, the RBI was nationalised
on 1 January 1949.
</item 6>

<item 7>
Manoj Bhargava
Manoj Bhargava is an Indian American businessman and philanthropist. He is the founder and CEO of Innovations Ventures LLC (dba Living Essentials LLC), the
company known for producing the 5 - hour Energy drink. By 2012 the brand had grown to do an estimated $1 billion in sales. In 2015, Bhargava pledged 99% of his
net worth to improving the well - being of the world's less fortunate.
</item 7>

<item 8>
East India Company
By 1803, at the height of its rule in India, the British East India company had a private army of about 260,000 -- twice the size of the British Army, with
Indian revenues of £13,464,561, and expenses of £14,017,473. The company eventually came to rule large areas of India with its private armies, exercising
military power and assuming administrative functions. Company rule in India effectively began in 1757 and lasted until 1858, when, following the Indian
Rebellion of 1857, the Government of India Act 1858 led to the British Crown's assuming direct control of the Indian subcontinent in the form of the new British
Raj.
</item 8>

<item 9>
Temples of modern India
Temples of modern India was a term coined by India's first Prime Minister Jawahar Lal Nehru while inaugurating Bhakra Nangal Dam to describe scientific research
institutes, steel plants, power plants, dams being launched in India after independence to jumpstart scientific and industrial progress. Dams are known as
temples of modern India. These projects were part of his vision of development of modern India with a mix of heavy industries and scientific research
institutes.
</item 9>

<item 10>
Indian National Army
Under Bose's leadership, the INA drew ex-prisoners and thousands of civilian volunteers from the Indian expatriate population in Malaya (present - day Malaysia)
and Burma. This second INA fought along with the Imperial Japanese Army against the British and Commonwealth forces in the campaigns in Burma, in Imphal and at
Kohima, and later against the successful Burma Campaign of the Allies.
</item 10>

<item 11>
India and weapons of mass destruction
India Nuclear programme start date 1967 First nuclear weapon test 18 May 1974 First fusion weapon test 11 May 1998 Most recent test 13 May 1998 Largest - yield
test 20 - 60 kt total Number of tests to date 6 Peak stockpile 110 - 120 Current stockpile 110 - 120 Maximum missile range 5,000 - 5,800 km (Agni - V) NPT Party
No Smiling Buddha Declared (Pokhran - II) Disputed (Pokhran - II) 2016 estimate Agni V
</item 11>

<item 12>
News World India
News World India Launched August 2015 Owned by F7 Broadcast Pvt. Ltd. Picture format 4: 3 (576i, SDTV) Country India Language Hindi Broadcast area PAN India
Headquarters Film City, Noida, Uttar Pradesh Website (1) (2) (3) Availability Satellite Tata Sky Channel No. 525 Airtel Channel No. 324 Den Channel No. 312 (UP,
UK) Cable DigiCable Channel No. 225 (Mumbai, Maharashtra) InDigital Channel No 380 (Mum, MH) Den Channel No 326 (Mum, MH) JPR Digital Channel No. 185 (Mum, MH)
DIGI Space Channel No. 176 (Mum, MH) SSS Channel No. 172 (Mum, MH) Hathway Channel No. 226 (Mum, MH) Digicable Channel No. 205 (MP Bhopal) Digicable Channel No.
307 (Indore) Digicable Channel No. 225 (Jabalpur)
</item 12>

<item 13>
Hyderabad
Hyderabad's role in the pearl trade has given it the name "City of Pearls" and up until the 18th century, the city was also the only global trading centre for
large diamonds. Industrialisation began under the Nizams in the late 19th century, helped by railway expansion that connected the city with major ports. From
the 1950s to the 1970s, Indian enterprises, such as Bharat Heavy Electricals Limited (BHEL), Nuclear Fuel Complex (NFC), National Mineral Development
Corporation (NMDC), Bharat Electronics (BEL), Electronics Corporation of India Limited (ECIL), Defence Research and Development Organisation (DRDO), Hindustan
Aeronautics Limited (HAL), Centre for Cellular and Molecular Biology (CCMB), Centre for DNA Fingerprinting and Diagnostics (CDFD), State Bank of Hyderabad (SBH)
and Andhra Bank (AB) were established in the city. The city is home to Hyderabad Securities formerly known as Hyderabad Stock Exchange (HSE), and houses the
regional office of the Securities and Exchange Board of India (SEBI).
</item 13>

<item 14>
Nirbhay
Nirbhay (Sanskrit:"Dauntless/Fearless") is a long range, all-weather, subsonic cruise missile designed and developed in India by the Defence Research and
Development Organisation. The missile can be launched from multiple platforms and is capable of carrying conventional and nuclear warheads. It is currently
under development and undergoing flight trials.
</item 14>

<item 15>
Ashoka Chakra (military decoration)
Radhakrishnan Nair Harshan # 2007 Chuni Lal # 2007 Vasanth Venugopal # Triveni Singh # Sanjog Chhetri # 2002 Surinder Singh # 2002 Rambeer Singh Tomar # Kamlesh
Kumari # 2000 Sudhir Kumar Walia # 1997 Puneet Nath Datt # 1997 Shanti Swarup Rana # Arun Singh Jasrotia # 1995 Rajiv Kumar Joon # 1995 Sujjan Singh # 1995
Harsh Uday Singh Gaur Neelakantan Jayachandran Nair Rakesh Singh Sandeep Sankhla 1991 Randhir Prasad Verma Neerja Bhanot # 1985 Chhering Mutup 1985 Nirbhay
Singh # 1985 Bhawani Datt Joshi 1985 Ram Prakash Roperia 1985 Jasbir Singh Raina 1985 Bhukant Misra 1985 Rakesh Sharma 1984 Gennadi Strekalov 1984 Yury Malyshev
1981 Cyrus Addie Pithawalla
</item 15>

<item 16>
Indian National Congress
The Indian National Congress (pronunciation (help info)) (INC, often called Congress) is a broadly based political party in India. Founded in 1885, it was the
first modern nationalist movement to emerge in the British Empire in Asia and Africa. From the late 19th century, and especially after 1920, under the
leadership of Mahatma Gandhi, Congress became the principal leader of the Indian independence movement, with over 15 million members and over 70 million
participants. Congress led India to independence from Great Britain, and powerfully influenced other anti-colonial nationalist movements in the British Empire.
</item 16>

<item 17>
Roshni Nadar
Roshni Nadar grew up in Delhi, studied in Vasant Valley School and graduated from Northwestern University majoring in Communication with a focus on
Radio/TV/Film. She also graduated with a Masters in Business Administration having a focus on Social Enterprise Management and Strategy from the Kellogg School
of Management. She worked in various companies as a producer before joining HCL. Within a year of her joining HCL, she was elevated as executive director and
CEO of HCL Corporation.
</item 17>

<item 18>
Indian National Army
The Indian National Army (INA; Azad Hind Fauj / ˈɑːzɑːð ˈhinð ˈfɔːdʒ /; lit.: Free Indian Army) was an armed force formed by Indian nationalists in 1942 in
Southeast Asia during World War II. Its aim was to secure Indian independence from British rule. It formed an alliance with Imperial Japan in the latter's
campaign in the Southeast Asian theatre of WWII. The army was first formed in 1942 under Mohan Singh, by Indian PoWs of the British - Indian Army captured by
Japan in the Malayan campaign and at Singapore. This first INA collapsed and was disbanded in December that year after differences between the INA leadership
and the Japanese military over its role in Japan's war in Asia. It was revived under the leadership of Subhas Chandra Bose after his arrival in Southeast Asia
in 1943. The army was declared to be the army of Bose's Arzi Hukumat - e-Azad Hind (the Provisional Government of Free India).
</item 18>

<item 19>
Rail transport in India
The first passenger train in India ran between Bombay (Bori Bunder) and Thane on 16 April 1853. The 14 - carriage train was hauled by three steam locomotives:
Sahib, Sindh and Sultan. It could carry 400 people and ran on a line of 34 kilometres (21 mi) built and operated by GIPR. This line was built in 1,676 mm (5 ft
6 in) broad gauge, which became the standard for railways in the country. In Eastern India, the first passenger railway train ran from Howrah (near Calcutta) to
Hoogly on 15 August 1854. The 39 - kilometre (24 mi) line was built and operated by EIR. In May 1854 the Bombay -- Thane line was extended to Kalyan by building
India's first railway bridge, the Dapoorie viaduct, over Ulhas river. The line was extended to Khopoli in 1855. In August 1855, EIR Express and Fairy Queen
steam locomotives started hauling trains.
</item 19>

<item 20>
History of India
During this period, Bengal witnessed an intellectual awakening that is in some way similar to the Renaissance in Europe during the 16th century, although
Europeans of that age were not confronted with the challenge and influence of alien colonialism. This movement questioned existing orthodoxies, particularly
with respect to women, marriage, the dowry system, the caste system, and religion. One of the earliest social movements that emerged during this time was the
Young Bengal movement, which espoused rationalism and atheism as the common denominators of civil conduct among upper caste educated Hindus. It played an
important role in reawakening Indian minds and intellect across the sub-continent.
</item 20>
=== END ITEM id=a7f8918952dab6a4 ===

=== ITEM id=8b76e5587af7256c ===
Gold sentences and facts:
Sentence 0: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 0.0: There were significant earlier attempts to reform the Catholic Church before Luther, such as those of Jan Hus, Peter Waldo, and John Wycliffe.
  Fact 0.1: Martin Luther is widely acknowledged to have started the Reformation with the Ninety-five Theses.
  Fact 0.2: Luther began by criticising the sale of indulgences.
  Fact 0.3: Luther insisted that the Pope had no authority over purgatory.
  Fact 0.4: Luther held that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 0.5: The Protestant Reformation incorporated doctrinal changes including a complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 0.6: The Protestant Reformation held that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 0.7: The core motivation behind the Reformation's changes was theological.
  Fact 0.8: Other factors played a part in the Reformation, including the rise of nationalism.
  Fact 0.9: Other factors included the Western Schism, which eroded loyalty to the Papacy.
  Fact 0.10: Other factors included the perceived corruption of the Roman Curia.
  Fact 0.11: Other factors included the impact of humanism.
  Fact 0.12: Other factors included the new learning of the Renaissance, which questioned much traditional thought.
Sentence 1: Egidio Vagnozzi (26 February 1906 – 26 December 1980) was an Italian Cardinal of the Catholic Church. He served as the second president of the Prefecture for the Economic Affairs of the Holy See from 1968 until his death, and was elevated to the cardinalate in 1967.
  Fact 1.0: Egidio Vagnozzi (26 February 1906 – 26 December 1980) was an Italian Cardinal of the Catholic Church.
  Fact 1.1: Egidio Vagnozzi served as the second president of the Prefecture for the Economic Affairs of the Holy See from 1968 until his death.
  Fact 1.2: Egidio Vagnozzi was elevated to the cardinalate in 1967.
Sentence 2: Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
  Fact 2.0: Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church.
  Fact 2.1: Luther held fast to the belief that Mary was a perpetual virgin.
  Fact 2.2: Luther held fast to the belief that Mary was the Theotokos or Mother of God.
  Fact 2.3: Special attention is given to the assertion that Luther, some three hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view.
  Fact 2.4: Others maintain that Luther in later years changed his position on the Immaculate Conception, which at that time was undefined in the Church.
  Fact 2.5: Others maintain that Luther kept the sinlessness of Mary throughout her life.
  Fact 2.6: For Luther, early in his life, the Assumption of Mary was an understood fact.
  Fact 2.7: Luther later stated that the Bible did not say anything about the Assumption of Mary.
  Fact 2.8: Luther later stopped celebrating the feast of the Assumption.
  Fact 2.9: For Luther, Mary and the saints do live on after death.
  Fact 2.10: Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics.
  Fact 2.11: Luther's views on Mary are intimately linked to his Christocentric theology and its consequences for liturgy and piety.
  Fact 2.12: Luther, while revering Mary, came to criticize the 'Papists' for blurring the line between high admiration of the grace of God in a human being and religious service given to another creature.
  Fact 2.13: Luther considered the Roman Catholic practice of celebrating saints' days and making intercessory requests to Mary and other departed saints to be idolatry.
  Fact 2.14: Luther's final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death.
Sentence 3: Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
  Fact 3.0: Wittenberg is a district in the east of Saxony-Anhalt, Germany.
  Fact 3.1: The district of Anhalt-Bitterfeld neighbours Wittenberg to the west, clockwise.
  Fact 3.2: The district-free city of Dessau-Roßlau is a neighbour of Wittenberg.
  Fact 3.3: The districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg are neighbours of Wittenberg.
  Fact 3.4: The district of Nordsachsen in the Free State of Saxony is a neighbour of Wittenberg.

Retrieved items:
<item 1>
Switzerland
Christianity is the predominant religion of Switzerland (about 71% of resident population and 75% of Swiss citizens), divided between the Catholic Church
(38.21% of the population), the Swiss Reformed Church (26.93%), further Protestant churches (2.89%) and other Christian denominations (2.79%). There has been a
recent rise in Evangelicalism. Immigration has brought Islam (4.95%) and Eastern Orthodoxy (around 2%) as sizeable minority religions. According to a 2015 poll
by Gallup International, 12% of Swiss people self-identified as "convinced atheists."
</item 1>

<item 2>
Reformation
Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe --
Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences,
insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The
Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola
scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these
changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the
perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
</item 2>

<item 3>
Zhejiang
The rapid development of religions in Zhejiang has driven the local committee of ethnic and religious affairs to enact measures to rationalise them in 2014,
variously named "Three Rectifications and One Demolition" operations or "Special Treatment Work on Illegally Constructed Sites of Religious and Folk Religion
Activities" according to the locality. These regulations have led to cases of demolition of churches and folk religion temples, or the removal of crosses from
churches' roofs and spires. An exemplary case was that of the Sanjiang Church.
</item 3>

<item 4>
San Pietro a Ovile, Siena
San Pietro a Ovile is a medieval Roman Catholic church located in Via del Giglio in Siena, Region of Tuscany, Italy.
</item 4>

<item 5>
San Pietro in Montorio
The Church of San Pietro in Montorio was built on the site of an earlier 9th-century church dedicated to Saint Peter on Rome's Janiculum hill. It serves as a
shrine, marking the supposed site of St. Peter's crucifixion.
</item 5>

<item 6>
Mantua Cathedral
Mantua Cathedral () in Mantua, Lombardy, northern Italy, is a Roman Catholic cathedral dedicated to Saint Peter. It is the seat of the Bishop of Mantua.
</item 6>

<item 7>
Sant'Eustachio
Sant'Eustachio is a Roman Catholic titular church and minor basilica in Rome, named for the martyr Saint Eustace. It is located on Via di Sant'Eustachio in the
rione Sant'Eustachio, a block west of the Pantheon and via della Rotonda, and a block east of Sant'Ivo alla Sapienza and the Via della Dogana Vecchia.
</item 7>

<item 8>
Pope Paul VI
Upon his election to the papacy, Montini took the pontifical name Paul VI (the first to take the name "Paul" since 1605) to indicate a renewed worldwide mission
to spread the message of Christ, following the example of Apostle St. Paul.[citation needed] He re-convened the Second Vatican Council, which was automatically
closed with the death of John XXIII, and gave it priority and direction. After the council had concluded its work, Paul VI took charge of the interpretation and
implementation of its mandates, often walking a thin line between the conflicting expectations of various groups within Catholicism. The magnitude and depth of
the reforms affecting all fields of Church life during his pontificate exceeded similar reform policies of his predecessors and successors. Paul VI was a Marian
devotee, speaking repeatedly to Marian congresses and mariological meetings, visiting Marian shrines and issuing three Marian encyclicals. Following his famous
predecessor Saint Ambrose of Milan, he named Mary as the Mother of the Church during the Second Vatican Council. Paul VI sought dialogue with the world, with
other Christians, other religions, and atheists, excluding nobody.
</item 8>

<item 9>
Jesus Varela
Jesus Y. Varela (December 18, 1927 – February 23, 2018) is a Filipino prelate of the Catholic Church. He became the Bishop Emeritus of the Roman Catholic
Diocese of Sorsogon on his retirement on April 16, 2003. He was appointed bishop of Sorsogon on November 27, 1980 Prior to that he served as the first ever
sitting Bishop of then Diocese of Ozamiz. He also served as the Auxiliary Bishop of the Roman Catholic Archdiocese of Zamboanga and titular Bishop of Tatilti.
</item 9>

<item 10>
Egidio Vagnozzi
Egidio Vagnozzi (26 February 1906 – 26 December 1980) was an Italian Cardinal of the Catholic Church. He served as the second president of the Prefecture for
the Economic Affairs of the Holy See from 1968 until his death, and was elevated to the cardinalate in 1967.
</item 10>

<item 11>
Anthony Maria Zaccaria
Saint Anthony Maria Zaccaria (Italian: Antonio Maria Zaccaria) (1502 – 5 July 1539) was an early leader of the Counter Reformation, the founder of religious
orders (Barnabites) and a promoter of the devotion to the Passion of Christ, the Eucharist and the renewal of the religious life among the lay people. His feast
day is celebrated on 5 July.
</item 11>

<item 12>
Antonio Tosti
Antonio Tosti (4 October 1776 – 20 March 1866) was Catholic Cardinal-Priest of San Pietro in Montorio in Rome and later Camerlengo of the Sacred College of
Cardinals and Librarian of the Vatican Library.
</item 12>

<item 13>
Mission San Carlos Borromeo de Carmelo
1770 Founding priest (s) Father Presidente Junípero Serra Founding Order Second Headquarters of the Alta California Mission System 1771 -- 1815; 1819 -- 1824;
1827 -- 1830 Military district Third Native tribe (s) Spanish name (s) Esselen, Ohlone Costeño Native place name (s) Ekheya Baptisms 3,827 Marriages 1,032
Burials 2,837 Secularized 1834 Returned to the Church 1859 Governing body Roman Catholic Diocese of Monterey Current use Parish Church / Minor Basilica U.S.
National Register of Historic Places Official name: Carmel Mission Designated October 15, 1966 Reference no. 66000214 U.S. National Historic Landmark Designated
October 9, 1960 California Historical Landmark Reference no. 135 Website http://carmelmission.org
</item 13>

<item 14>
Sacro Cuore di Cristo Re
Sacro Cuore di Cristo Re is a Roman Catholic church (minor basilica) in Rome, designed between the 1920s and 1930s by Marcello Piacentini.
</item 14>

<item 15>
Zhejiang
Catholicism arrived 400 years ago in the province and Protestantism 150 years ago. Zhejiang is one of the provinces of China with the largest concentrations of
Protestants, especially notable in the city of Wenzhou. In 1999 Zhejiang's Protestant population comprised 2.8% of the provincial population, a small percentage
but higher than the national average.
</item 15>

<item 16>
Venice
Mestre, Marghera, Murano, Burano, Giudecca, Lido, Zelarino Government Mayor Luigi Brugnaro (independent) Area Total 414.57 km (160.07 sq mi) Elevation 1 m (3
ft) Population (2018) Total 260,897 Density 630 / km (1,600 / sq mi) Demonym (s) (it) Veneziano, pl. Veneziani (en) Venetian, pl. Venetians Time zone UTC + 1
(CET) Summer (DST) UTC + 2 (CEST) Postal code 30100 Dialing code 041 ISTAT code 027042 Patron saint St. Mark the Evangelist Saint day 25 April Website Official
website
</item 16>

<item 17>
Eidsvåg Church
Eidsvåg Church () is a parish church in Bergen municipality in Hordaland county, Norway. It is located in the Eidsvåg neighborhood in the city of Bergen. The
church is part of the Eidsvåg parish in the Arna og Åsane deanery in the Diocese of Bjørgvin. The large, white, concrete church was built in 1981 by the
architectural firm "Lund + Slaatto Arkitekter". The church is a large cube shape, and it seats 300 people, and the main sanctuary is expandable up to 550
people.
</item 17>

<item 18>
Church of St. Leodegar (Lucerne)
The Church of St. Leodegar (German: St. Leodegar im Hof or Hofkirche St. Leodegar) is a Roman Catholic church in the city of Lucerne, Switzerland. It was built
in parts from 1633 to 1639 on the foundation of the Roman basilica which had burnt in 1633. This church was one of the few built north of the Alps during the
Thirty Years War and one of the largest art history rich churches of the German late renaissance period.
</item 18>

<item 19>
Poste Vaticane
Poste Vaticane is an organization responsible for postal service in Vatican City. The organization is part of the Post and Telegraphy Service.
</item 19>

<item 20>
Dutch Republic
In the Union of Utrecht of 20 January 1579, Holland and Zeeland were granted the right to accept only one religion (in practice, Calvinism). Every other
province had the freedom to regulate the religious question as it wished, although the Union stated every person should be free in the choice of personal
religion and that no person should be prosecuted based on religious choice. William of Orange had been a strong supporter of public and personal freedom of
religion and hoped to unite Protestants and Catholics in the new union, and, for him, the Union was a defeat. In practice, Catholic services in all provinces
were quickly forbidden, and the Reformed Church became the "public" or "privileged" church in the Republic.
</item 20>

<item 21>
Roncalli High School (Indiana)
Roncalli High School is a Catholic high school located in Indianapolis, Indiana. It is located on the south side of Indianapolis and run by the Roman Catholic
Archdiocese of Indianapolis. Roncalli is named for Pope John XXIII, Angelo Giuseppe Roncalli.
</item 21>

<item 22>
Mosaic
In the small shrine of San Vittore in ciel d'oro, now a chapel of Sant'Ambrogio, every surface is covered with mosaics from the second half of the 5th century.
Saint Victor is depicted in the center of the golden dome, while figures of saints are shown on the walls before a blue background. The low spandrels give space
for the symbols of the four Evangelists.
</item 22>

<item 23>
Vevay, Indiana
Vevay ( ) is a town located in Jefferson Township, Switzerland County, Indiana, United States, along the Ohio River. It is the county seat of Switzerland
County. The population was 1,683 at the 2010 census.
</item 23>

<item 24>
Mission San Juan Capistrano (Texas)
Mission San Juan Capistrano (originally christened in 1716 as "La Misión San José de los Nazonis" and located in East Texas) was founded in 1731 by Spanish
Catholics of the Franciscan Order, on the eastern banks of the San Antonio River in present-day San Antonio, Texas. The new settlement (part of a chain of
Spanish missions) was named for a 15th-century theologian and warrior priest who resided in the Abruzzo region of Italy. The mission San Juan was named after
Saint John of Capestrano.
</item 24>

<item 25>
Roman Catholic Diocese of San Luis
The Roman Catholic Diocese of San Luis, is located in the city of San Luis, capital city of San Luis Province in the Cuyo region of Argentina.
</item 25>

<item 26>
Humanism
After 1517, when the new invention of printing made these texts widely available, the Dutch humanist Erasmus, who had studied Greek at the Venetian printing
house of Aldus Manutius, began a philological analysis of the Gospels in the spirit of Valla, comparing the Greek originals with their Latin translations with a
view to correcting errors and discrepancies in the latter. Erasmus, along with the French humanist Jacques Lefèvre d'Étaples, began issuing new translations,
laying the groundwork for the Protestant Reformation. Henceforth Renaissance humanism, particularly in the German North, became concerned with religion, while
Italian and French humanism concentrated increasingly on scholarship and philology addressed to a narrow audience of specialists, studiously avoiding topics
that might offend despotic rulers or which might be seen as corrosive of faith. After the Reformation, critical examination of the Bible did not resume until
the advent of the so-called Higher criticism of the 19th-century German Tübingen school.
</item 26>

<item 27>
Teodoro Buontempo
Born in Carunchio, Chieti, graduated in accounting, Buontempo started the first political experiences in Ortona, then, in 1968, he moved to Rome where he
founded one of the first free Italian radios, "Radio Alternativa", whose headquarters in Via Sommacampagna became the focus of dozens of initiatives by the
young members of the MSI-DN party. Member of the Central Committee of the MSI-DN from the 70s, in 1981 he was elected city councilor of Rome, and promptly
re-elected until 1997. He was also member of the Italian parliament from 1992 al 2006, at first with MSI-DN, later with Alleanza Nazionale. In 2007 he came out
from the party due to disagreements with the secretary Gianfranco Fini and joined the movement La Destra in which he had the role of president until his death.
From 2010 until his death he was also assessor to the House of the Lazio Regional government under the Renata Polverini presidency.
</item 27>

<item 28>
Joseph De Piro
Giuseppe De Piro or Joseph De Piro, (2 November 1877 – 17 September 1933) was a Roman Catholic priest and missionary. He founded The Missionary Society of St
Paul (MSSP) in June 1910 with a charism that Maltese priests would become missionaries. Presently holding the status of Servant of God, he is a candidate for
beatification.
</item 28>

<item 29>
David Bowden
Bowden was born in England, educated at Newcastle Boys' High School and ordained in 1960. He began his ordained ministry with curacies in Armidale and West
Tamworth. He was the incumbent at Warialda, Savona (New York, United States), Berkeley (California), Glen Innes and Terrigal. He was Archdeacon of the Central
Coast from 1985 to 1992; and of Newcastle until his ordination to the episcopate.
</item 29>

<item 30>
Governor of Vatican City
The post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano in Italian) was held by Marchese Camillo Serafini from the foundation of
the state in 1929 until his death in 1952. No successor was appointed, and the post itself was not mentioned in the Fundamental Law of Vatican City State issued
by Pope John Paul II on 26 November 2000, which entered into force on 22 February 2001.
</item 30>

<item 31>
San Pietro, Modena
The Monastery and Church of San Pietro (St Peter) is a building complex located on Via San Pietro in central Modena, Italy. The site still hosts an active
Benedictine monastery, and the temple now serves as a parish church.
</item 31>

<item 32>
Innocenzo Ferrieri
Innocenzo Ferrieri (1810–1887) was an Italian cardinal of the Roman Catholic Church. Ferrieri was appointed Titular Archbishop of Side on 4 October 1847. He was
elevated to Cardinal on 13 March 1868 by Pope Pius IX and appointed Cardinal-Priest of the Cardinal Titular Church of Santa Cecilia on 24 September 1868.
</item 32>

<item 33>
Edward Alacampe
Edward Alacampe (1581 – 6 February 1646), an English Jesuit, became a member of the English College, Rome in 1605. Three years later he entered the Society of
Jesus; in 1614, he was at the new college in Liege. Afterwards, he held the office of procurator at Rome, and died in the house of probation at Ghent.
</item 33>

<item 34>
Municipio XIX
The Municipio XIX was an administrative subdivision of the city of Rome. Following the administrative reform of 11 March 2013, it was suppressed and merged into
the new, and coextensive, Municipio XIV. Its territory is situated to the north-west part of the municipality of Rome.
</item 34>

<item 35>
Francisco H. Vázquez
Francisco H. Vázquez (born June 11, 1949 in Guadalajara, Jalisco, Mexico) is a Mexican-American scholar and public intellectual. Vázquez is currently a tenured
professor of the history of ideas and director of the Hutchins Institute for Public Policy Studies and Community Action at the nationally known Hutchins School
of Liberal Studies at Sonoma State University. He is also the director of the Hutchins Institute for Public Policy Studies and Community Action. He co-authored
the prominent book "Latino/a Thought: Culture, Politics, and Society", (Rowman & Littlefield) with University of California Irvine professor Rodolfo D. Torres
in 2003. A second edition by Vázquez alone was issued on December 2008.
</item 35>

<item 36>
First Great Awakening
The revival began with Jonathan Edwards in Northampton, Massachusetts. Edwards came from Puritan, Calvinist roots, but emphasized the importance and power of
immediate, personal religious experience. Religious experience had to be immediate, he taught. He distrusted hierarchy and catechisms. His sermons were
``solemn, with a distinct and careful enunciation, and a slow cadence. ''His sermons were powerful and attracted a large following. Anglican preacher George
Whitefield visited from England; he continued the movement, traveling throughout the colonies and preaching in a more dramatic and emotional style, accepting
everyone into his audiences. Both Edwards and Whitefield were slave owners and believed that blacks would acquire absolute equality with whites in the
Millennial church.
</item 36>

<item 37>
Pope Paul VI
He saw himself as a humble servant for a suffering humanity and demanded significant changes of the rich in North America and Europe in favour of the poor in
the Third World. His positions on birth control, promulgated most famously in the 1968 encyclical Humanae vitae, and other political issues, were often
controversial, especially in Western Europe and North America.
</item 37>

<item 38>
Heresy
Within six years of the official criminalization of heresy by the Emperor, the first Christian heretic to be executed, Priscillian, was condemned in 386 by
Roman secular officials for sorcery, and put to death with four or five followers. However, his accusers were excommunicated both by Ambrose of Milan and Pope
Siricius, who opposed Priscillian's heresy, but "believed capital punishment to be inappropriate at best and usually unequivocally evil". For some years after
the Reformation, Protestant churches were also known to execute those they considered heretics, including Catholics. The last known heretic executed by sentence
of the Roman Catholic Church was Spanish schoolmaster Cayetano Ripoll in 1826. The number of people executed as heretics under the authority of the various
"ecclesiastical authorities"[note 1] is not known.[note 2] One of the first examples of the word as translated from the Nag Hammadi's Apocalypse of Peter was"
they will cleave to the name of a dead man thinking that they will become pure.
</item 38>

<item 39>
Sanjiang Church
Sanjiang Church (三江基督教堂) was a Christian church located in Yongjia County, near Wenzhou, in Zhejiang Province, China. The church was completed in December 2013.
The city of Wenzhou is a port city believed to have China's largest Christian community. Local Christians claim as many as 15 percent of the residents
Christians with the majority being Protestant. British missionary George Stott had set up churches in this area towards the end of the 19th century.
</item 39>

<item 40>
Taddeo d'Este
Taddeo d'Este died suddenly while attempting to take Mozzanica on 21 June 1448. His state funeral was held in Brescia.
</item 40>

<item 41>
Protestantism
During the Reformation, the term was hardly used outside of the German politics. The word evangelical (German: evangelisch), which refers to the gospel, was
much more widely used for those involved in the religious movement. Nowadays, this word is still preferred among some of the historical Protestant
denominations, above all the ones in the German-speaking area such as the EKD. The German word evangelisch means Protestant, and is different from the German
evangelikal, which refers to churches shaped by Evangelicalism. The English word evangelical usually refers to Evangelical Protestant churches, and therefore
not to Protestantism as a whole. It traces its roots back to the Puritans in England, where Evangelicalism originated, and then was brought to the United
States. The word reformatorisch is used as an alternative for evangelisch in German, and is different from English reformed (German: reformiert), which refers
to churches shaped by ideas of John Calvin, Huldrych Zwingli and other Reformed theologians.
</item 41>

<item 42>
Louis J. Gallagher
Born in Boston, Louis J. Gallagher entered the Society of Jesus on August 15, 1905, and was ordained as a priest in 1920, and worked for a while as the
headmaster of Xavier High School in New York City (1921–22).
</item 42>

<item 43>
Presbyterianism
The biggest Presbyterian church is the National Presbyterian Church in Mexico (Iglesia Nacional Presbiteriana de México), which has around 2,500,000 members and
associates and 3000 congregations, but there are other small denominations like the Associate Reformed Presbyterian Church in Mexico which was founded in 1875
by the Associate Reformed Church in North America. The Independent Presbyterian Church and the Presbyterian Reformed Church in Mexico, the National Conservative
Presbyterian Church in Mexico are existing churches in the Reformed tradition.
</item 43>

<item 44>
History of The Church of Jesus Christ of Latter-day Saints
The Church of Jesus Christ of Latter - day Saints traces its origins to western New York, where Joseph Smith, founder of the Latter Day Saint movement, was
raised. Joseph Smith gained a small following in the late 1820s as he was dictating the Book of Mormon, which he said was a translation of words found on a set
of ``golden plates ''that had been buried near his home in western New York by an indigenous American prophet. On April 6, 1830, in western New York, Smith
organized the religion's first legal church entity, the Church of Christ. The church rapidly gained a following, who viewed Smith as their prophet. The main
body of the church moved first to Kirtland, Ohio in the early 1830s, then to Missouri in 1838, where the 1838 Mormon War with other Missouri settlers ensued,
culminating in adherents being expelled from the state under Missouri Executive Order 44 signed by the governor of Missouri. After Missouri, Smith built the
city of Nauvoo, Illinois, near which Smith was killed.
</item 44>

<item 45>
Dutch Republic
During the Republic, any person who wished to hold public office had to conform to the Reformed Church and take an oath to this effect. The extent to which
different religions or denominations were persecuted depended much on the time period and regional or city leaders. In the beginning, this was especially
focused on Roman Catholics, being the religion of the enemy. In 17th-century Leiden, for instance, people opening their homes to services could be fined 200
guilders (a year's wage for a skilled tradesman) and banned from the city. Throughout this, however, personal freedom of religion existed and was one factor –
along with economic reasons – in causing large immigration of religious refugees from other parts of Europe.
</item 45>

<item 46>
Foligno Cathedral
Foligno Cathedral () is a Roman Catholic cathedral situated on the Piazza della Repubblica in the center of Foligno, Italy. The cathedral, built on the site of
an earlier basilica, is dedicated to the patron saint of the city, the martyr Felician of Foligno (San Feliciano), who was buried here in 251 AD. It is the seat
of the Bishop of Foligno.
</item 46>

<item 47>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 47>

<item 48>
San Pietro in Ciel d'Oro
San Pietro in Ciel d'Oro (Italian for "Saint Peter in Golden Sky") is a Roman Catholic basilica (and a former cathedral) of the Augustinians in Pavia, Italy, in
the Lombardy region. Its name refers to the mosaics of gold leaf behind glass tesserae that decorates the ceiling of the apse. The plain exterior is of brick,
with sandstone quoins and window framing. The paving of the church floor is now lower than the modern street level of Piazza San Pietro in Ciel d'Oro, which
lies before its façade.
</item 48>

<item 49>
Edward Pugh
He was educated at Leeds University and the College of the Resurrection, Mirfield. Ordained in 1934 he began his career with a curacy at Staveley, Derbyshire.
From here he became Vicar of Norwell, Nottinghamshire and then Harrington, Cumbria along with his appointment as the first Archdeacon of West Cumberland.
Appointment to the episcopate followed in 1970 — he was consecrated at York Minster on Michaelmas day (29 September) 1970 — and he retired nine years later.
</item 49>

<item 50>
Mission San Juan Capistrano
Founding priest (s) Fermín Lasuén (1st) Father Presidente Junípero Serra and Gregório Amúrrio (2nd) Founding Order Seventh Military district First Native tribe
(s) Spanish name (s) Acjachemen Juaneño Native place name (s) Quanís Savit, Sajavit Baptisms 4,340 Confirmations 1,182 Marriages 1,153 Burials 3,126 Neophyte
population 900 Secularized 1833 Returned to the Church 1865 Governing body Roman Catholic Diocese of Orange Current use Chapel / Museum U.S. National Register
of Historic Places Designated September 3, 1971 Reference no. 71000170 California Historical Landmark Reference no. # 200 Website http://www.missionsjc.com
</item 50>
=== END ITEM id=8b76e5587af7256c ===
