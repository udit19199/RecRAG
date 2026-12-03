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

=== ITEM id=1285d44b4caaea65 ===
Gold sentences and facts:
Sentence 0: Patabendi Don Jinadasa Nandasiri Wijeweera (; 14 July 1943 – 13 November 1989) known as Rohana Wijeweera, was a Sri Lankan Marxist politician, revolutionary and the founding leader of the Janatha Vimukthi Peramuna. Wijeweera led the party in two unsuccessful insurrections in Sri Lanka, in 1971 and 1987 to 1989.
  Fact 0.0: Patabendi Don Jinadasa Nandasiri Wijeweera was born on 14 July 1943.
  Fact 0.1: Patabendi Don Jinadasa Nandasiri Wijeweera died on 13 November 1989.
  Fact 0.2: Patabendi Don Jinadasa Nandasiri Wijeweera was known as Rohana Wijeweera.
  Fact 0.3: Rohana Wijeweera was a Sri Lankan Marxist politician.
  Fact 0.4: Rohana Wijeweera was a revolutionary.
  Fact 0.5: Rohana Wijeweera was the founding leader of the Janatha Vimukthi Peramuna.
  Fact 0.6: Rohana Wijeweera led the Janatha Vimukthi Peramuna in two unsuccessful insurrections in Sri Lanka.
  Fact 0.7: The first insurrection led by Rohana Wijeweera took place in 1971.
  Fact 0.8: The second insurrection led by Rohana Wijeweera took place from 1987 to 1989.
Sentence 1: Dimuthu Bandara Abayakoon (born September 6, 1971) is a Sri Lankan politician, belonging to the Janatha Vimukthi Peramuna. In the 2004 election he was elected as a representative of Kandy District in the Parliament of Sri Lanka, standing as a United People's Freedom Alliance candidate. He resides in Kandy.
  Fact 1.0: Dimuthu Bandara Abayakoon was born on September 6, 1971.
  Fact 1.1: Dimuthu Bandara Abayakoon is a Sri Lankan politician.
  Fact 1.2: Dimuthu Bandara Abayakoon belongs to the Janatha Vimukthi Peramuna.
  Fact 1.3: Dimuthu Bandara Abayakoon was elected in the 2004 election as a representative of Kandy District in the Parliament of Sri Lanka.
  Fact 1.4: Dimuthu Bandara Abayakoon stood in the 2004 election as a United People's Freedom Alliance candidate.
  Fact 1.5: Dimuthu Bandara Abayakoon resides in Kandy.

Retrieved items:
<item 1>
Sid French
Sid French (1920–1979) was a British communist activist and organiser, former Surrey district secretary of the Communist Party of Great Britain (CPGB) and the
founding general secretary of the New Communist Party of Britain.
</item 1>

<item 2>
Jack Fellure
Lowell Jackson Fellure (born October 3, 1931) is an American perennial political candidate and retired engineer. He was the presidential nominee of the
Prohibition Party for the 2012 presidential election.
</item 2>

<item 3>
Buddhism
Formal membership varies between communities, but basic lay adherence is often defined in terms of a traditional formula in which the practitioner takes refuge
in The Three Jewels: the Buddha, the Dharma (the teachings of the Buddha), and the Sangha (the Buddhist community). At the present time, the teachings of all
three branches of Buddhism have spread throughout the world, and Buddhist texts are increasingly translated into local languages. While in the West Buddhism is
often seen as exotic and progressive, in the East it is regarded as familiar and traditional. Buddhists in Asia are frequently well organized and well funded.
In countries such as Cambodia and Bhutan, it is recognized as the state religion and receives government support. Modern influences increasingly lead to new
forms of Buddhism that significantly depart from traditional beliefs and practices.
</item 3>

<item 4>
Vincenzo Lavarra
Vincenzo Lavarra (born January 27, 1954) is an Italian politician and a Member of the European Parliament. He is a member of the Democrats of the Left (DS),
which is a part of the Socialist Group in the European Parliament. Lavarra is a member of the Committee on Industry, Research and Energy and the delegation for
relations with the countries of Southeast Asia and the Association of Southeast Asian Nations. He is a substitute on the Committee on Agriculture and Rural
Development and the delegation for relations with the People's Republic of China.
</item 4>

<item 5>
David Dacko
David Dacko (; 24 March 1930 – 20 November 2003) was a Central African politician who served as the 1st President of the Central African Republic from 14 August
1960 to 1 January 1966, and 3rd President from 21 September 1979 to 1 September 1981. After his second removal from power in a "coup d'état" led by General
André Kolingba, he pursued an active career as an opposition politician and presidential candidate with many loyal supporters; Dacko was an important political
figure in the country for over 50 years.
</item 5>

<item 6>
Political party
The modern Conservative Party was created out of the 'Pittite' Tories of the early 19th century. In the late 1820s disputes over political reform broke up this
grouping. A government led by the Duke of Wellington collapsed amidst dire election results. Following this disaster Robert Peel set about assembling a new
coalition of forces. Peel issued the Tamworth Manifesto in 1834 which set out the basic principles of Conservatism; – the necessity in specific cases of reform
in order to survive, but an opposition to unnecessary change, that could lead to "a perpetual vortex of agitation". Meanwhile, the Whigs, along with free trade
Tory followers of Robert Peel, and independent Radicals, formed the Liberal Party under Lord Palmerston in 1859, and transformed into a party of the growing
urban middle-class, under the long leadership of William Ewart Gladstone.
</item 6>

<item 7>
Leonard Shayo
Leonard Shayo (born 1948) is a Tanzanian politician and member of the Demokrasia Makini party. Running as the party's presidential candidate in the 14 December
2005 elections, Shayo placed ninth out of ten candidates, receiving 0.15% of the vote.
</item 7>

<item 8>
Ar-Namys
Ar-Namys (, meaning "Dignity") is a political party in Kyrgyzstan founded on July 9, 1999 by former Prime Minister Felix Kulov. The party quickly became the
nation's leading opposition party but was barred from the 2000 parliamentary elections. However, since the party was barred its members formed a bloc with the
Democratic Movement of Kyrgyzstan. With Kulov serving time for criminal charges, the party's members worked over the next years to both clear his name and
establish a broad opposition coalition.
</item 8>

<item 9>
Alexander Aris
Alexander Aris Myint San Aung (, ; born 12 April 1973) is an English civil rights activist. Alexander Aris is the elder son of Aung San Suu Kyi and Michael
Aris. He is also a grandson of Aung San, who achieved the Independence Of Myanmar (although he was assassinated in 1947, one year before the Independence)
</item 9>

<item 10>
Indian National Congress
The Indian National Congress (pronunciation (help info)) (INC, often called Congress) is a broadly based political party in India. Founded in 1885, it was the
first modern nationalist movement to emerge in the British Empire in Asia and Africa. From the late 19th century, and especially after 1920, under the
leadership of Mahatma Gandhi, Congress became the principal leader of the Indian independence movement, with over 15 million members and over 70 million
participants. Congress led India to independence from Great Britain, and powerfully influenced other anti-colonial nationalist movements in the British Empire.
</item 10>

<item 11>
Sri Lanka Matha
There are differing accounts as to the origin of the Sri Lanka Matha. The most widely held view is that Sri Lankan composer Ananda Samarakoon wrote the music
and lyrics to the song inspired / influenced by Bengali poet Rabindranath Tagore. A minority suggest that Tagore wrote the anthem in full. Some have suggested
that Tagore wrote the music whilst Samarakoon wrote the lyrics. Samarakoon had been a pupil of Tagore at Visva - Bharati University, Santiniketan. After
returning to Ceylon Samarakoon taught music at Mahinda College, Galle. The song, which was then known as Namo Namo Mata, was first sung by students at Mahinda
College. After it was sung by the choir from Musaeus College, Colombo at a public event it became hugely popular in Ceylon and was widely played on radio.
</item 11>

<item 12>
Reformed Political Party
The Reformed Political Party (, SGP) is an orthodox Calvinist political party in the Netherlands. The term "Reformed" is not a reference to political reform but
is a synonym for Calvinism—a major branch of Protestantism. The SGP is the oldest political party in the Netherlands in its current form, and has for its entire
existence been in opposition. The party has, owing to its orthodox political ideals and its traditional role in the opposition, been called a testimonial party.
Since the general election of 2017, it has held 3 of the 150 seats of the House of Representatives.
</item 12>

<item 13>
Moroccan Communist Party
The first congress of the Moroccan Communist Party, held in April 1946 issued an appeal to the people of Morocco to join forces in the struggle for
independence, for democratic freedoms and improving the situation of the workers. In the manifesto "For the unification and independence of Morocco", issued in
August 1946, the party the need to create a united national front. Communists actively participated in armed struggles against the French colonial authorities
in the period 1953-1956. After the proclamation of the sovereign State of Morocco in 1956, the party advocated strengthening national independence, the
evacuation of foreign troops from Morocco, the elimination of foreign military bases, liberation of the country from foreign domination monopolies, for the
nationalization of banks, mining companies, agrarian reform, raising the standard of living of the masses. The party was banned at several occasions, and its
leaders were harassed by authorities. In July 1968 the Moroccan Communist Party founded the Party of Liberation and Socialism, which was banned in 1969.
</item 13>

<item 14>
Chengara Surendran
Chengara Surendran (born 31 January 1968) is a member of the 14th Lok Sabha of India. He represented the Adoor constituency of Kerala and is a member of the
Communist Party of India (CPI) political party.
</item 14>

<item 15>
Ajit Kumar Panja
Ajit Kumar Panja (13 September 1936 – 14 November 2008) was a Union minister of state in the Government of India. He was a member of Indian National Congress
party but left it to join Trinamool Congress. He was born in Calcutta, and studied law at the Scottish Church College, Calcutta and at the Lincoln's Inn. A
lawyer by profession, he authored many books. He was also a stage actor who enacted the role of Ramakrishna Paramahansa in Kolkata.
</item 15>

<item 16>
Politics of Japan
Several political parties exist in Japan, however, the politics of Japan have primarily been dominated by the LDP since 1955, with the DPJ playing an important
role as opposition several times. LDP was a ruling party during decades since 1955. Despite of existence of multiple parties, other parties were completely
ignored. Most of the prime ministers were elected from inner factions of LDP.
</item 16>

<item 17>
Teodoro Buontempo
Born in Carunchio, Chieti, graduated in accounting, Buontempo started the first political experiences in Ortona, then, in 1968, he moved to Rome where he
founded one of the first free Italian radios, "Radio Alternativa", whose headquarters in Via Sommacampagna became the focus of dozens of initiatives by the
young members of the MSI-DN party. Member of the Central Committee of the MSI-DN from the 70s, in 1981 he was elected city councilor of Rome, and promptly
re-elected until 1997. He was also member of the Italian parliament from 1992 al 2006, at first with MSI-DN, later with Alleanza Nazionale. In 2007 he came out
from the party due to disagreements with the secretary Gianfranco Fini and joined the movement La Destra in which he had the role of president until his death.
From 2010 until his death he was also assessor to the House of the Lazio Regional government under the Renata Polverini presidency.
</item 17>

<item 18>
Dalit Buddhist movement
The Dalit Buddhist movement (also known as Neo-Buddhist movement) is a socio - political movement by Dalits in India started by B.R. Ambedkar. It radically
re-interpreted Buddhism and created a new school of Buddhism called Navayana. The movement has sought to be a socially and politically engaged form of Buddhism.
</item 18>

<item 19>
National Woman's Party
The National Woman's Party, like the Congressional Union, was under the leadership of Alice Paul, who learned from militant suffragettes in Britain who used a
variety of tactics to gain publicity for the cause of suffrage. Paul's strategy was to use publicity to hold the party in power, the Democratic Party and
President Woodrow Wilson, responsible for the status of woman suffrage. Starting in January 1917, NWP members known as Silent Sentinels continued their quest
for equality by protesting outside the White House.
</item 19>

<item 20>
Sheikh Mukhtar Mohamed Hussein
Sheikh Mukhtar Mohamed Hussein (, ‎; 1912 – June 12, 2012) was the speaker of the Somali parliament, and briefly an interim President of Somalia in 1969.
</item 20>

<item 21>
Alfred Kurella
Alfred Kurella (May 2, 1895 – June 12, 1975) was a German author and functionary of the Socialist Unity Party of Germany (SED) in East Germany.
</item 21>

<item 22>
Vaikom Padmanabha Pillai
Vaikom Padmanabha Pillai (1767–1809) was a militia leader and military officer of the Kingdom of Travancore (now roughly the Indian state of Kerala). In 1808 he
led an uprising against British control in Travancore. He was captured in 1809 and hanged for his role in the rebellion.
</item 22>

<item 23>
Pirate Party (Belgium)
The Pirate Party of Belgium (, ) is a political party in Belgium. Based on the model of the Swedish Pirate Party, it supports reform of copyright law, the
abolition of patents, and respect for privacy. It was a founding member of Pirate Parties International.
</item 23>

<item 24>
Sidney Peel
Peel was the second son of Arthur Peel, 1st Viscount Peel, Speaker of the House of Commons and the youngest son of Prime Minister Sir Robert Peel, Bt. His
mother was Adelaide, daughter of William Stratford Dugdale. Peel sat as Member of Parliament for Uxbridge bretween 1918 and 1922. He was also a Colonel in the
British Army. In 1936 he was created a Baronet, of Eyeworth in the County of Bedford.
</item 24>

<item 25>
The Sun (United Kingdom)
Politically, The Sun in the early Murdoch years, remained nominally Labour. It supported the Labour Party led by Harold Wilson in the 1970 General Election,
with the headline "Why It Must Be Labour" but by February 1974 it was calling for a vote for the Conservative Party led by Edward Heath while suggesting that it
might support a Labour Party led by James Callaghan or Roy Jenkins. In the October election an editorial asserted: "ALL our instincts are left rather than right
and we would vote for any able politician who would describe himself as a Social Democrat."
</item 25>

<item 26>
Rohana Wijeweera
Patabendi Don Jinadasa Nandasiri Wijeweera (; 14 July 1943 – 13 November 1989) known as Rohana Wijeweera, was a Sri Lankan Marxist politician, revolutionary and
the founding leader of the Janatha Vimukthi Peramuna. Wijeweera led the party in two unsuccessful insurrections in Sri Lanka, in 1971 and 1987 to 1989.
</item 26>

<item 27>
United States presidential nominating convention
In 1831 the Anti-Masonic Party convened in Baltimore, Maryland to select a single presidential candidate agreeable to the whole party leadership in the 1832
presidential election. The National Republican and Democratic Parties soon followed suit.
</item 27>

<item 28>
Patani United Liberation Organisation
The Patani United Liberation Organisation (Malay: Pertubuhan Pembebasan Bersatu Patani; abbreviated PULO) is a separatist insurgent group in Thailand, calling
for an independent Patani. The PULO, along with others, is currently fighting for the independence of Thailand's predominantly Malay Muslim south.
</item 28>

<item 29>
Political party
Political parties, still called factions by some, especially those in the governmental apparatus, are lobbied vigorously by organizations, businesses and
special interest groups such as trade unions. Money and gifts-in-kind to a party, or its leading members, may be offered as incentives. Such donations are the
traditional source of funding for all right-of-centre cadre parties. Starting in the late 19th century these parties were opposed by the newly founded
left-of-centre workers' parties. They started a new party type, the mass membership party, and a new source of political fundraising, membership dues.
</item 29>

<item 30>
Eugene V. Debs
Eugene Victor Debs (November 5, 1855 – October 20, 1926) was an American socialist, political activist, trade unionist, one of the founding members of the
Industrial Workers of the World (IWW) and five times the candidate of the Socialist Party of America for President of the United States. Through his
presidential candidacies as well as his work with labor movements, Debs eventually became one of the best-known socialists living in the United States.
</item 30>

<item 31>
David Lloyd George
David Lloyd George, 1st Earl Lloyd-George of Dwyfor, (17 January 1863 – 26 March 1945) was a British statesman and Liberal Party politician. He was the last
Liberal to serve as Prime Minister of the United Kingdom.
</item 31>

<item 32>
United States Marijuana Party
The United States Marijuana Party (officially the U.S. Marijuana Party™) is a cannabis political party in the United States founded in 2002 by Loretta Nall
specifically to end the war on drugs and to legalize cannabis. Their policies also include other socially libertarian positions. The party is active in Vermont,
has local chapters in several other states, and is affiliated with international cannabis political parties.
</item 32>

<item 33>
Prisdang
Prince Prisdang was born in Bangkok, as Prince Prisdang Chumsai, a grandson of Rama III. He was educated in Singapore and in England, subsequently graduated
with all the top awards from King's College London in 1876. The event was reported in "The Times" of London on 7 July that year.
</item 33>

<item 34>
Salim Rubai Ali
Rubai Ali's NF joined with other parties in 1975, creating the United Political Organisation NF (التنظيم السياسي الموحد الجبهة القومية), all rival parties were
outlawed earlier. He opposed the idea of the Yemeni Socialist Party's (YSP) future creation promoted by Abdul Fattah Ismail. He appointed Muhammad Ali Haitham
as his Prime Minister when he became Chairman. Haitham served until August 1971, when he was replaced by Ali Nasir Muhammad. In 1978, Ali Nasir Muhammad
overthrew and executed Rubai Ali, after a short battle which took place in Almodowar Palace, located in At-Tawahi, Aden, which Rubai Ali used as a
fortification.
</item 34>

<item 35>
Party for the Netherlands
Party for the Netherlands () (PVN) is a Dutch right-wing Fortuynist political party founded in August 2006 by Hilbrand Nawijn, a member of the Dutch House of
Representatives.
</item 35>

<item 36>
Bodindecha
Chao Phraya Bodindecha (, , 1777–1849), personal name Sing Sinhaseni (), was one of the most prominent political and military figures of the early Bangkok
Rattanakosin Kingdom. Bodindecha was both a top military general () and Chief Minister in charge of civilian affairs as the "Akkhra Maha Senabodi" () of the
"Samuha Nayok" ) during the reign of King Rama III. He was known for putting down the Laotian Rebellion (1826–1828} (ปราบกบฎ) of Lord Anouvong of Vientiane
(เจ้าอนุวงศ์ เวียงจันทน์) and for campaigns during the Siamese-Vietnamese Wars of 1831–1834 and 1841–1845.
</item 36>

<item 37>
National Renaissance Party (Dominican Republic)
The National Renaissance Party () is a minor political party in the Dominican Republic. It first contested national elections in 1994, when it failed to win a
seat. They again failed to win a seat in 1998, whilst their candidate received less than 1% of the vote in the 2000 presidential elections. For the 2002
elections it was part of the victorious Dominican Revolutionary Party-led alliance. It ran alone in the 2006 elections, but received only 0.1% of the national
vote, failing to win a seat.
</item 37>

<item 38>
Political party
The UK political system, while technically a multi-party system, has functioned generally as a two-party (sometimes called a "two-and-a-half party") system;
since the 1920s the two largest political parties have been the Conservative Party and the Labour Party. Before the Labour Party rose in British politics the
Liberal Party was the other major political party along with the Conservatives. Though coalition and minority governments have been an occasional feature of
parliamentary politics, the first-past-the-post electoral system used for general elections tends to maintain the dominance of these two parties, though each
has in the past century relied upon a third party to deliver a working majority in Parliament. (A plurality voting system usually leads to a two-party system, a
relationship described by Maurice Duverger and known as Duverger's Law.) There are also numerous other parties that hold or have held a number of seats in
Parliament.
</item 38>

<item 39>
Bhanwar Singh Dangawas
Bhanwar Singh Dangawas (7 June 1929 – 2 July 2012) was a member of the 14th Lok Sabha of India. He represented the Nagaur constituency of Rajasthan and was a
member of the Bharatiya Janata Party (BJP) political party.
</item 39>

<item 40>
Ilmari Auer
Auer was a member of the Parliament of Finland from 1919–1922 and 1924–1927 representing the National Progressive Party. He was again in the Parliament from
1929–1930, this time representing the Agrarian Party. On all three occasions, Auer was elected from the constituency of Uusimaa Province. He was 2nd Minister of
Agriculture in the cabinet of Lauri Ingman in 1924 and became Minister of Agriculture after the Agrarian Party withdrew from the cabinet.
</item 40>

<item 41>
Denny Januar Ali
Denny Januar Ali, known as Denny JA (born 4 January 1963 in Palembang, South Sumatra) is an intellectual entrepreneur and best-selling author. He holds records
in the academic, political, social media, literature and cultural worlds in Indonesia.
</item 41>

<item 42>
Dilipkumar Gandhi
Dilipkumar Mansukhlal Gandhi (born 9 May 1951) is an Indian politician and a member of the Bharatiya Janata Party (BJP) political party. He is a current member
of the 16th Lok Sabha of India.
</item 42>

<item 43>
Said Ramadan
He was the son-in-law of Hassan al-Banna, the Muslim Brotherhood's founder, and emerged as one of the brotherhood's main leaders in the 1950s. Ramadan was often
accused by the Egyptian government of Gamal Abdul Nasser of being in the CIA's pay; after being expelled from Egypt for his activities, Ramadan moved to Saudi
Arabia where he was one of the original members of the constituent council of the Muslim World League, a charity and missionary group funded by the Saudi
government. From the 1950s, he was considered the Muslim Brotherhood's unofficial "foreign minister." He reestablished branches of the Muslim Brotherhood in
Jordan, Syria, Lebanon and Saudi Arabia between 1956 and 1958.
</item 43>

<item 44>
Dissolution of the Soviet Union
On December 7, 1989, the Communist Party of Lithuania under the leadership of Algirdas Brazauskas, split from the Communist Party of the Soviet Union and
abandoned its claim to have a constitutional ``leading role ''in politics. A smaller loyalist faction of the Communist Party, headed by hardliner Mykolas
Burokevičius, was established and remained affiliated with the CPSU. However, Lithuania's governing Communist Party was formally independent from Moscow's
control -- a first for Soviet Republics and a political earthquake that prompted Gorbachev to arrange a visit to Lithuania the following month in a futile
attempt to bring the local party back under control. The following year, the Communist Party lost power altogether in multiparty parliamentary elections which
had caused Vytautas Landsbergis to become the first non-Communist president of Lithuania since its forced incorporation into the USSR.
</item 44>

<item 45>
Cesare Procaccini
Procaccini was a member of the Communist Refoundation Party of Fausto Bertinotti since 1998, but in 2010 he passed to the Party of Italian Communists and after
only three years he was appointed General Secretary of the party, taking the place of PdCI's historical leader Oliviero Diliberto.
</item 45>

<item 46>
Siddhi Savetsila
Siddhi Savetsila was born in Bangkok. He comes from an aristocratic background. His father was a high-ranking official in the royal government. His paternal
grandfather was Henry Alabaster who was the British consul in Siam during the reign of King Rama IV (Mongkut) and then served as an advisor to King Rama V
(Chulalongkorn). His mother was an offspring of the influential Bunnag family, the daughter of Thet Bunnag (later Chao Phraya Suraphan Phisut), making him a
direct descendant of Somdet Chao Phraya Borom Maha Prayurawongse.
</item 46>

<item 47>
Indian National Army
Under Bose's leadership, the INA drew ex-prisoners and thousands of civilian volunteers from the Indian expatriate population in Malaya (present - day Malaysia)
and Burma. This second INA fought along with the Imperial Japanese Army against the British and Commonwealth forces in the campaigns in Burma, in Imphal and at
Kohima, and later against the successful Burma Campaign of the Allies.
</item 47>

<item 48>
Thoma Çami
Thoma Çami was a Cham Albanian leader and one of the main contributors to the revival of Albanian culture during the National Renaissance of Albania. He was a
founder and the first chairman of the organization "Bashkimi", the best-known cultural club of the Albanian National Awakening. He also wrote the first
scholarly history book for Albanian schools, but died before the Albanian declaration of independence.
</item 48>

<item 49>
Yakov Chubin
Yakov Chubin also known as Yakov Shub (Mstsislaw, Mogilyov Governorate, 1893 – Moscow, November 1956) served as the seventh General Secretary of the Communist
Party of the Turkmen SSR.
</item 49>

<item 50>
Simon Sabiani
Simon Sabiani (1888 in Casamaccioli, Corsica, France – 1956 in Barcelona, Spain) was a French businessman and politician. He served as a member of the Chamber
of Deputies from 1928 to 1936.
</item 50>

<item 51>
Badureliya Sports Club
Badureliya Sports Club is a first-class cricket team in Sri Lanka. It plays its home matches at Surrey Village Cricket Ground, Maggona.
</item 51>

<item 52>
1989 Tiananmen Square protests
Party and government leaders Name Position (s) in 1989 Deng Xiaoping Chairman of the Central Military Commission; de facto ``paramount leader ''Chen Yun
Chairman of the CPC Central Advisory Commission Zhao Ziyang General Secretary of the Communist Party of China First Vice-Chairman of the Central Military
Commission Li Peng Premier of the People's Republic of China Qiao Shi Secretary of the CPC Central Commission for Discipline Inspection Secretary of the CPC
Political and Legislative Affairs Committee Hu Qili First Secretary of the Secretariat of the Communist Party Yao Yilin First Vice Premier of the People's
Republic of China Yang Shangkun President of the People's Republic of China Vice-Chairman of the Central Military Commission Li Xiannian Chairman of the
Conference National Committee Wan Li Chairman of the Congress Standing Committee Wang Zhen Vice President of the People's Republic of China Jiang Zemin
Communist Party Shanghai Municipal Secretary Li Ximing Communist Party Beijing Municipal Secretary Zhu Rongji Mayor of Shanghai Chen Xitong Mayor of Beijing Hu
Jintao Communist Party Tibet Regional Secretary Wen Jiabao Chief of the General Office of the Communist Party of China Bold text indicates membership in the
Politburo Standing Committee Italics text indicates Great Eminent Officials
</item 52>

<item 53>
Independent Turkey Party
The Independent Turkey Party (, BTP) is a nationalist and Kemalist political party founded on 25 September 2001 by Haydar Baş.
</item 53>

<item 54>
Sri Lanka Matha
There are differing accounts as to the origin of the Sri Lanka Matha. The most widely held view is that Sri Lankan composer Ananda Samarakoon wrote the music
and lyrics to the song inspired / influenced by Bengali poet Rabindranath Tagore. A minority suggest that Tagore wrote the anthem in full. Some have suggested
that Tagore wrote the music whilst Samarakoon wrote the lyrics. Tagore being directly involved in the creation of the song has been denied by some historians
like Indian Lipi Ghosh and Sri Lankan Sandagomi Coperahewa. Samarakoon had been a pupil of Tagore at Visva - Bharati University, Santiniketan. After returning
to Ceylon Samarakoon taught music at Mahinda College, Galle. The song, which was then known as Namo Namo Mata, was first sung by students at Mahinda College.
After it was sung by the choir from Musaeus College, Colombo at a public event it became hugely popular in Ceylon and was widely played on radio.
</item 54>

<item 55>
Leader of Opposition (Uganda)
The Leader of Opposition (LOP) in Uganda is the title bestowed upon the elected leader of the largest political party not within the ruling government. The
Leader of Opposition appoints and heads an alternative Shadow Cabinet whose duty is to challenge and influence government legislation on the floor of Parliament
The current Leader of Opposition and first Ugandan female to hold the position is Hon. Winnie Kiiza of the Forum for Democratic Change. The Opposition in Uganda
is made up of members from Forum for Democratic Change, Democratic Party, Uganda People's Congress, Congress Party and JEEMA.
</item 55>

<item 56>
Azerbaijan People's Government
The Firqah-i Dimukrat, or Azerbaijani Democratic Party (ADP), publicly announced its formation in Tabriz on September 3, 1945 by a group of veteran communists
headed by Ja'far Pishevari. After the announcement, the communist, Soviet-supported Tudeh party dissolved its Azerbaijan chapter and ordered its members to join
ADP. ADP expanded throughout Iranian Azerbaijan, and initiated a local coup d'état with help from Soviet army, who prevented the Iranian army from intervening.
During the first week of September 1945, the Azerbaijani Democratic Party, led by Ja'far Pishevari, a long-time leader of the revolutionary movement in Gilan,
declared itself to be in control of Iranian Azerbaijan, promised liberal democratic reforms, and disbanded the local branch of Tudeh. Later in September 1945,
at its first congress, the Azerbaijani Democratic Party authorized the formation of a peasant's militia.
</item 56>

<item 57>
Constitutional Movement
The Constitutional Movement was a right wing political group in the United Kingdom. It was formed in 1979 by Andrew Fountaine as the National Front
Constitutional Movement, a splinter group from the National Front. Offering a more moderate alternative to the NF, the Constitutional Movement claimed to have
2000 members by 1980.
</item 57>

<item 58>
Vitaliy Kononov
Vitaly Mykolayovych Kononov (; born 2 April 1950 in Kobuleti, Adjara) was a candidate in the 2004 Ukrainian presidential election, nominated by the Green Party
of Ukraine, which he then chaired. He was a national deputy of Ukraine, and been concerned with issues such as youth politics, physical training and sport.
Since 1999, he has been a member of the Board of Ukrainian-wide union of democratic forces "Consent". He was also a presidential candidate in 1999, receiving
0.29% of the votes and finished 11th of 13 candidates.
</item 58>

<item 59>
Shiromani Akali Dal (Amritsar)
Shiromani Akali Dal (Amritsar), registered with the Election Commission of India as Shiromani Akali Dal (Simranjit Singh Mann), is a splinter group, led by
Simranjit Singh Mann, of the Shiromani Akali Dal. Akali Dal Amritsar was formed on 1 May 1994 at Shri Akal Takht (highest temporal seat of Sikhs), a six-member
committee of Simranjit Singh Mann, Capt. Amarinder Singh, Retd col. Jasmer Singh Bala, Bhai Manjit singh, Surjit Singh Barnala and Jagdev Singh Talwandi was
constituted to build up the structure of new party. Later on Simranjit singh Mann was elected the president of Akali Dal Amritsar unanimously. which had made
first by master tara singh
</item 59>

<item 60>
Political party
During the 19th and 20th century, many national political parties organized themselves into international organizations along similar policy lines. Notable
examples are The Universal Party, International Workingmen's Association (also called the First International), the Socialist International (also called the
Second International), the Communist International (also called the Third International), and the Fourth International, as organizations of working class
parties, or the Liberal International (yellow), Hizb ut-Tahrir, Christian Democratic International and the International Democrat Union (blue). Organized in
Italy in 1945, the International Communist Party, since 1974 headquartered in Florence has sections in six countries.[citation needed] Worldwide green parties
have recently established the Global Greens. The Universal Party, The Socialist International, the Liberal International, and the International Democrat Union
are all based in London. Some administrations (e.g. Hong Kong) outlaw formal linkages between local and foreign political organizations, effectively outlawing
international political parties.
</item 60>

<item 61>
Dimuthu Bandara Abayakoon
Dimuthu Bandara Abayakoon (born September 6, 1971) is a Sri Lankan politician, belonging to the Janatha Vimukthi Peramuna. In the 2004 election he was elected
as a representative of Kandy District in the Parliament of Sri Lanka, standing as a United People's Freedom Alliance candidate. He resides in Kandy.
</item 61>

<item 62>
Barnabas
Although the date, place, and circumstances of his death are historically unverifiable, Christian tradition holds that Barnabas was martyred at Salamis, Cyprus,
in 61 AD. He is traditionally identified as the founder of the Cypriot Orthodox Church. The feast day of Barnabas is celebrated on June 11.
</item 62>

<item 63>
Liberal Party of Australia
The contemporary Liberal Party generally advocates economic liberalism (see New Right). Historically, the party has supported a higher degree of economic
protectionism and interventionism than it has in recent decades. However, from its foundation the party has identified itself as anti-socialist. Strong
opposition to socialism and communism in Australia and abroad was one of its founding principles. The party's founder and longest-serving leader Robert Menzies
envisaged that Australia's middle class would form its main constituency.
</item 63>

<item 64>
Movement for Changes
In the 2006 parliamentary election, the party ran for the first time, winning 11 of 81 seats. It became a vocal opposition party and forged links with the Serb
People's Party and the Socialist People's Party of Montenegro in an attempt to unify the country's political opposition.
</item 64>

<item 65>
John Darling and Son
John Darling and Son was an Australian wheat merchant and flour milling company founded in Adelaide, South Australia, for many years the largest in Australia.
It was founded by John Darling Sr. (1831–1905), a businessman of Scottish origin, and Member of Parliament for 25 years. He was succeeded by his eldest son,
John Darling, Jr. (1852–1914), also a Member of Parliament, then by Harold Gordon Darling. It was registered as a private company in Victoria in 1953 with three
directors: Norman Darling, Leonard Darling, and Leonard Gordon Darling.
</item 65>

<item 66>
Confederation of Regions Party of Canada
The Confederation of Regions Party (CoR) was a right-wing federal political party in Canada founded in 1984 by Elmer Knutson. It was founded as a successor to
the Western Canada Federation (West-Fed), a non-partisan organization, to fight the Liberal Party of Canada. The CoR aimed to fill the void on the right of the
political spectrum left by the decline of the Social Credit Party of Canada and the growing unpopularity among westerners of the Progressive Conservative Party
of Canada under the leadership of Brian Mulroney.
</item 66>

<item 67>
Shiromaniam Madhavan
Shiromaniam Madhavan (1944 - 29 June 1994), son of a founding member of the National Federation Party (NFP), was a Fiji Indian politician who served in the
Labasa Town Council and the House of Representatives. He contested numerous elections for different political parties.
</item 67>

<item 68>
Jewish Workers Bund in Poland
The Jewish Workers Bund in Poland was a short-lived alliance formed in January 1897, formed by the Jewish section of the Polish Socialist Party (consisting of
ex-yeshiva students) and the Vilna-based Jewish Social Democratic group (which since the summer of 1895 had sent agitators to Warsaw, including John Mill, to
establish their movement there). But the alliance soon fell apart, as the PPS Jewish section accused the Jewish Social Democrats of indifference to the Polish
national question. The Jewish Social Democrats founded the General Jewish Labour Bund later the same year.
</item 68>

<item 69>
Justice Party (United States)
The Justice Party USA is a political party in the United States. It was organized in November 2011 by a group of political activists including former mayor of
Salt Lake City Rocky Anderson as an alternative to what he saw as a duopoly of the two major political parties. One of the major goals of the Justice Party is
removing corporate influence and other concentrated wealth from politics.
</item 69>

<item 70>
Central African Republic
In the Ubangi-Shari Territorial Assembly election in 1957, MESAN captured 347,000 out of the total 356,000 votes, and won every legislative seat, which led to
Boganda being elected president of the Grand Council of French Equatorial Africa and vice-president of the Ubangi-Shari Government Council. Within a year, he
declared the establishment of the Central African Republic and served as the country's first prime minister. MESAN continued to exist, but its role was limited.
After Boganda's death in a plane crash on 29 March 1959, his cousin, David Dacko, took control of MESAN and became the country's first president after the CAR
had formally received independence from France. Dacko threw out his political rivals, including former Prime Minister and Mouvement d'évolution démocratique de
l'Afrique centrale (MEDAC), leader Abel Goumba, whom he forced into exile in France. With all opposition parties suppressed by November 1962, Dacko declared
MESAN as the official party of the state.
</item 70>

<item 71>
List of Ramon Magsaysay Award winners
Year Recipient Nationality or Base Country Pandurang Shastri Athavale India 2001 Oung Chanthol Cambodia 2001 Dita Indah Sari Indonesia 2002 Sandeep Pandey India
2003 Aniceto Guterres Lopes Timor - Leste Benjamin Abadiano Philippines 2005 Hye - Ran Yoon South Korea 2006 Arvind Kejriwal India 2007 Chen Guangcheng China
2007 Chung To United States in Hong Kong 2008 Ananda Galappatti Sri Lanka 2009 Ka Hsaw Wa Burma 2011 Nileema Mishra India 2012 Ambrosius Ruwindrijarto Indonesia
2014 Randy Halasan Philippines 2015 Sanjiv Chaturvedi India 2016 Thodur Madabusi Krishna India
</item 71>

<item 72>
Albert Bedouce
Albert Bedouce (8 January 1869, Toulouse – 4 August 1947) was a French politician. He joined at first the French Workers' Party (POF), which in 1902 merged into
the Socialist Party of France (PSdF), which in turn merged into the French Section of the Workers' International (SFIO) in 1905. Bedouce was a member of the
Chamber of Deputies from 1906 to 1919 and from 1924 to 1940. He was Minister of Public Works from 1936 to 1937. In the 1939 presidential election Bedouce was
the candidate of the SFIO, but lost to Albert Lebrun, the candidate of the Democratic Republican Alliance. On 10 July 1940, he voted in favour of granting the
Cabinet presided by Marshal Philippe Pétain authority to draw up a new constitution, thereby effectively ending the French Third Republic and establishing Vichy
France. For this he was expelled from the SFIO after the Liberation of France. In 1945 he joined, with his associate Émile Berlia, the newly founded Democratic
Socialist Party (PSD).
</item 72>

<item 73>
UNO-96 Alliance
UNO-96 Alliance (), was a center-right Nicaraguan political party founded in 1996 by Alfredo César Aguirre, member of the National Opposition Union and campaign
advisor to former president Violeta Barrios de Chamorro. The UNO-96 alliance obtained a seat in the National Assembly in the 1996 Nicaraguan general elections.
</item 73>

<item 74>
Labour Party (UK)
The Communist Party of Great Britain was refused affiliation to the Labour Party between 1921 and 1923. Meanwhile, the Liberal Party declined rapidly, and the
party also suffered a catastrophic split which allowed the Labour Party to gain much of the Liberals' support. With the Liberals thus in disarray, Labour won
142 seats in 1922, making it the second largest political group in the House of Commons and the official opposition to the Conservative government. After the
election the now-rehabilitated Ramsay MacDonald was voted the first official leader of the Labour Party.
</item 74>

<item 75>
Jyoti Basu
In 1970, he narrowly escaped an assassination attempt at the Patna railway station. Though CPI(M) became the single largest party in the assembly elections in
1971, the party was refused the chance to form a ministry and presidents' Rule was imposed in West Bengal.
</item 75>

<item 76>
Father of the Nation
In postcolonial Africa, "father of the nation" was a title used by many leaders both to refer to their role in the independence movement as a source of
legitimacy, and to use paternalist symbolism as a source of continued popularity. On Joseph Stalin's seventieth birthday in 1949, he was bestowed with the title
"Father of Nations" for his establishment of "people's democracies" in countries occupied by the USSR after World War II.The title "Father of the Nation" is
sometimes politically contested. The 1972 Constitution of Bangladesh declared Sheikh Mujibur Rahman to be "father of the nation". The BNP government removed
this in 2004, to the protests of the oppostition Awami League, led by Rahman's daughter Sheikh Hasina. A motion in the Parliament of Slovakia to proclaim
controversial pre-war leader Andrej Hlinka "father of the nation" barely failed in September 2007.
</item 76>

<item 77>
Abraham Davenport
Abraham Davenport (1715 – November 20, 1789) was an American politician who served in the Connecticut Governor's Council during the American Revolution, and as
a colonel in the Connecticut state militia. He is famous for his response to his colleagues during New England's Dark Day, which many feared was a sign that the
Last Judgment was approaching. His response was: "I am against adjournment. The day of judgment is either approaching, or it is not. If it is not, there is no
cause for an adjournment; if it is, I choose to be found doing my duty. I wish therefore that candles may be brought."
</item 77>

<item 78>
David Bjornson
David Bjornson (born 7 July 1947 in Selkirk, Manitoba) was a member of the House of Commons of Canada from 1988 to 1993, serving in the 34th Canadian Parliament
for the Progressive Conservative party in the Selkirk riding. By career, he is an electrician.
</item 78>

<item 79>
Political party
At the same time, the political party reached its modern form, with a membership disciplined through the use of a party whip and the implementation of efficient
structures of control. The Home Rule League Party, campaigning for Home Rule for Ireland in the British Parliament was fundamentally changed by the great Irish
political leader Charles Stewart Parnell in the 1880s. In 1882, he changed his party's name to the Irish Parliamentary Party and created a well-organized grass
roots structure, introducing membership to replace "ad hoc" informal groupings. He created a new selection procedure to ensure the professional selection of
party candidates committed to taking their seats, and in 1884 he imposed a firm 'party pledge' which obliged MPs to vote as a bloc in parliament on all
occasions. The creation of a strict party whip and a formal party structure was unique at the time. His party's efficient structure and control contrasted with
the loose rules and flexible informality found in the main British parties; – they soon came to model themselves on the Parnellite model.
</item 79>

<item 80>
Know Nothing
The Native American Party, renamed the American Party in 1855 and commonly known as the Know Nothing movement, was an American nativist political party that
operated nationally in the mid-1850s. It was primarily anti-Catholic, xenophobic, and hostile to immigration, starting originally as a secret society. The
movement briefly emerged as a major political party in the form of the American Party. Adherents to the movement were to reply ``I know nothing ''when asked
about its specifics by outsiders, thus providing the group with its common name.
</item 80>

<item 81>
Liberal Party of Australia
The UAP had been formed as a new conservative alliance in 1931, with Labor defector Joseph Lyons as its leader. The stance of Lyons and other Labor rebels
against the more radical proposals of the Labor movement to deal the Great Depression had attracted the support of prominent Australian conservatives. With
Australia still suffering the effects of the Great Depression, the newly formed party won a landslide victory at the 1931 Election, and the Lyons Government
went on to win three consecutive elections. It largely avoided Keynesian pump-priming and pursued a more conservative fiscal policy of debt reduction and
balanced budgets as a means of stewarding Australia out of the Depression. Lyons' death in 1939 saw Robert Menzies assume the Prime Ministership on the eve of
war. Menzies served as Prime Minister from 1939 to 1941 but resigned as leader of the minority World War II government amidst an unworkable parliamentary
majority. The UAP, led by Billy Hughes, disintegrated after suffering a heavy defeat in the 1943 election.
</item 81>

<item 82>
Basotho National Party
The Basotho National Party is a political party in Lesotho, founded in the 1959 as the Basutoland National Party by Leabua Jonathan. He was Prime Minister from
1965 until the coup of 1986.
</item 82>

<item 83>
Vallabhbhai Patel
Vallabhbhai  Patel (31 October 1875 – 15 December 1950), popularly known as Sardar Patel, was an Indian politician. He served as the first Deputy Prime Minister
of India. He was an Indian barrister and statesman, a senior leader of the Indian National Congress and a founding father of the Republic of India who played a
leading role in the country's struggle for independence and guided its integration into a united, independent nation. In India and elsewhere, he was often
called Sardar, meaning "chief" in Hindi, Urdu, and Persian. He acted as Home Minister during the political integration of India and the Indo-Pakistani War of
1947.Patel was raised in the countryside of state of Gujarat. He was a successful lawyer. He subsequently organised peasants from Kheda, Borsad, and Bardoli in
Gujarat in non-violent civil disobedience against the British Raj, becoming one of the most influential leaders in Gujarat. He was appointed as the 49th
President of Indian National Congress, organising the party for elections in 1934 and 1937 while promoting the Quit India Movement.
</item 83>

<item 84>
Abraham Shimonaya
Mar Abraham Shimonaya (or "Shem'onaya", circa 1862–1915) was a Bishop of the Assyrian Church of the East who converted to Catholicism in 1903 and joined the
Chaldean Catholic Church. Between 1903 and his death in 1915 he was bishop of the Chaldean diocese of Hakkari.
</item 84>

<item 85>
Ndriçim Babasi
Ndriçim Babasi was a member of the Assembly of the Republic of Albania for the Democratic Party of Albania. He joined the assembly following local elections in
2011.
</item 85>

<item 86>
Barthélemy Boganda
Barthélemy Boganda (4 April 1910 – 29 March 1959) was the leading nationalist politician of what is now the Central African Republic. Boganda was active prior
to his country's independence, during the period when the area, part of French Equatorial Africa, was administered by France under the name of Oubangui-Chari.
He served as the first Prime Minister of the Central African Republic autonomous territory.
</item 86>

<item 87>
William Bross Lloyd
William Bross Lloyd (February 24, 1875 – June 30, 1946) was an American attorney and political activist. The oldest son of the muckraking journalist Henry
Demarest Lloyd and Jessie Bross, daughter of "Chicago Tribune" founder William Bross, William Bross Lloyd is best remembered as a founding member and financial
angel of the fledgling Communist Labor Party of America, forerunner of the Communist Party USA.
</item 87>

<item 88>
Republican Party (United States)
Founded in the Northern states in 1854 by anti-slavery activists, modernizers, ex Whigs and ex Free Soilers, the Republican Party quickly became the principal
opposition to the dominant Democratic Party and the briefly popular Know Nothing Party. The main cause was opposition to the Kansas -- Nebraska Act, which
repealed the Missouri Compromise by which slavery was kept out of Kansas. The Northern Republicans saw the expansion of slavery as a great evil. The first
public meeting of the general ``anti-Nebraska ''movement where the name`` Republican'' was suggested for a new anti-slavery party was held on March 20, 1854, in
a schoolhouse in Ripon, Wisconsin. The name was partly chosen to pay homage to Thomas Jefferson's Republican Party.
</item 88>

<item 89>
Adafersaw Yenadu
Adefrsew Yenadu(1873 - 1950) was an army commander, a member of the nobility of the Ethiopian Empire, and a patriot.
</item 89>

<item 90>
History of Australia
Politically, Robert Menzies and the Liberal Party of Australia dominated much of the immediate post war era, defeating the Labor government of Ben Chifley in
1949, in part over a Labor proposal to nationalise banks and following a crippling coal strike led by the Australian Communist Party. Menzies became the
country's longest-serving Prime Minister and the Liberal party, in coalition with the rural based Country Party, won every federal election until 1972.
</item 90>

<item 91>
Ercole Manfredi
He made significant career progress through the court of King Vajiravudh, but left government office to work privately as the country was going through
political change which abolished absolute monarchy and decreased government employment of foreigners. However, by adopting a Thai identity and way of life,
marrying a Thai woman and settling down permanently, Manfredi remained a relevant and respected figure in Thai architecture, and later became a lecturer at
Chulalongkorn University. His works include various royal residences and public institutions, ranging in style from Venetian Gothic to modernist, and
incorporated Thai traditional styles as well. He contributed to much of Bangkok's architectural heritage, but no complete records of his works were kept.
</item 91>

<item 92>
Jyoti Basu
Basu was elected to the Bengal Legislative Assembly in 1946, contesting the Railway constituency. He served as the Leader of Opposition for a long time when Dr.
Bidhan Chandra Roy was the Chief Minister of West Bengal. Jyoti Basu led a number of agitations against the State Government and earned enviable popularity as a
politician particularly among the students and youth. Beside organising the movements of the Railway Labourers, he led a movement by the teachers demanding a
hike in salary. When the Communist Party of India split in 1964, Basu became one of the first nine members of the Politburo of the newly formed Communist Party
of India (Marxist). In 1967 and 1969, Basu became Deputy Chief Minister of West Bengal in the United Front governments. In 1967, after the defeat of the
Congress Government, Jyoti Basu was sworn-in as the Deputy Chief Minister under the Chief Ministership of Ajoy Mukherjee. In 1970, he narrowly escaped an
assassination attempt at the Patna railway station.
</item 92>

<item 93>
Myanmar
In 1988, unrest over economic mismanagement and political oppression by the government led to widespread pro-democracy demonstrations throughout the country
known as the 8888 Uprising. Security forces killed thousands of demonstrators, and General Saw Maung staged a coup d'état and formed the State Law and Order
Restoration Council (SLORC). In 1989, SLORC declared martial law after widespread protests. The military government finalised plans for People's Assembly
elections on 31 May 1989. SLORC changed the country's official English name from the "Socialist Republic of the Union of Burma" to the "Union of Myanmar" in
1989.
</item 93>

<item 94>
National League for Opposing Woman Suffrage
The National League for Opposing Woman Suffrage was founded in London in December 1910 to oppose the extension of the voting franchise to women in the United
Kingdom. It was formed as an amalgamation of the Women's National Anti-Suffrage League and the Men's League for Opposing Woman Suffrage. Its first president was
Lord Cromer, and its executive committee consisted of seven men and seven women. In March 1912 Cromer was replaced by Lord Curzon and Lord Weardale as joint
presidents. It continued the publication of the "Anti-Suffrage Review" produced originally by the Women's National Anti-Suffrage League. In 1912 the first Welsh
branch opened in Bangor, following an upsurge in militant action in the country.
</item 94>

<item 95>
Madhusudan Mancha
Madhusudan Mancha is an auditorium in Dhakuria, Kolkata, West Bengal, India. It is named after Bengali poet Michael Madhusudan Dutt. This is controlled and
managed by the Information and Cultural Affairs Department, Government of West Bengal. This auditorium is regularly used for theatres. This auditorium is
inaugurated on 12 October 1995 by Jyoti Basu, Chief Minister of West Bengal at that time.
</item 95>

<item 96>
Tammany Hall
Tammany Hall, also known as the Society of St. Tammany, the Sons of St. Tammany, or the Columbian Order, was a New York City political organization founded in
1786 and incorporated on May 12, 1789, as the Tammany Society. It was the Democratic Party political machine that played a major role in controlling New York
City and New York State politics and helping immigrants, most notably the Irish, rise up in American politics from the 1790s to the 1960s. It typically
controlled Democratic Party nominations and political patronage in Manhattan from the mayoral victory of Fernando Wood in 1854 and used its patronage resources
to build a loyal, well - rewarded core of district and precinct leaders; after 1850 the great majority were Irish Catholics.
</item 96>

<item 97>
History of the Liberal Party of Canada
The Liberals are descended from the mid-19th century Reformers who agitated for responsible government throughout British North America. These included George
Brown, Robert Baldwin, William Lyon Mackenzie and the Clear Grits in Upper Canada, Joseph Howe in Nova Scotia, and the Patriotes and Rouges in Lower Canada led
by figures such as Louis - Joseph Papineau. The Clear Grits and Parti rouge sometimes functioned as a united bloc in the legislature of the Province of Canada
beginning in 1854, and a united Liberal Party combining both English and French Canadian members was formed in 1861.
</item 97>

<item 98>
Legality Movement Party
The Legality Movement Party (LMP) ( or PLL) is a right-wing monarchist political party in Albania, led by Shpetim Axhami. It supported the return to power of
the House of Zogu under Crown Prince Leka of the Albanians. In the 2001 elections it was part of the Union for Victory ("Bashkimi për Fitoren") coalition which
received 37.1% of the vote and 46 members of parliament.
</item 98>

<item 99>
Ben Shuldiner
Shuldiner (b. April 19, 1977) was raised in New York, though his family moved considerably when he was a child due to his father Joseph Shuldiner's involvement
in the movement to improve public housing (Joseph Shuldiner eventually became an undersecretary of housing in the Clinton Administration). When Ben Shuldiner
attended Harvard University as an undergraduate, he became involved in labor activism and was selected to join the inaugural class of the AFL-CIO’s Union
Summer, where he worked organizing day care workers in urban Chicago. On campus, he co-founded Harvard’s Progressive Student Labor Movement to fight for living
wages for university employees and also served as a sports writer for The Harvard Crimson. In addition to his primary study of History of Science, he took
graduate-level education courses to earn his teaching credentials and graduated Magna Cum Laude in 1999.
</item 99>

<item 100>
E. E. Aiken
Born in Newington, Connecticut, he graduated from Yale University in 1881, where he was Phi Beta Kappa and a member of Skull and Bones. The following year he
published "The Secret Society System." While not naming Skull and Bones, he objected to the exclusiveness of societies and fraternities. He wrote: "Real
friendship is not the result of formal compacts and societies; the spiritual bond is the true one, covenants of friendship are unnecessary, compacts are made
for different ends."
</item 100>
=== END ITEM id=1285d44b4caaea65 ===

=== ITEM id=43ed6945370a757c ===
Gold sentences and facts:
Sentence 0: Crime School is a 1938 Warner Bros. film directed by Lewis Seiler and starring the Dead End Kids and Humphrey Bogart.
  Fact 0.0: Crime School is a 1938 Warner Bros. film.
  Fact 0.1: Crime School was directed by Lewis Seiler.
  Fact 0.2: Crime School stars the Dead End Kids.
  Fact 0.3: Crime School stars Humphrey Bogart.
Sentence 1: During a film career of almost 30 years, Bogart appeared in more than 75 feature films. In 1999, the American Film Institute ranked Bogart as the greatest male star of Classic American cinema. Over his career, he received three Academy Award nominations for Best Actor, winning one (for The African Queen).
  Fact 1.0: Humphrey Bogart had a film career of almost 30 years.
  Fact 1.1: Humphrey Bogart appeared in more than 75 feature films.
  Fact 1.2: In 1999, the American Film Institute ranked Humphrey Bogart as the greatest male star of Classic American cinema.
  Fact 1.3: Humphrey Bogart received three Academy Award nominations for Best Actor.
  Fact 1.4: Humphrey Bogart won one Academy Award for Best Actor.
  Fact 1.5: Humphrey Bogart's Academy Award for Best Actor was for The African Queen.

Retrieved items:
<item 1>
Humphrey Bogart
During a film career of almost 30 years, Bogart appeared in more than 75 feature films. In 1999, the American Film Institute ranked Bogart as the greatest male
star of Classic American cinema. Over his career, he received three Academy Award nominations for Best Actor, winning one (for The African Queen).
</item 1>

<item 2>
The Paradine Case
The Paradine Case is a 1947 American film noir courtroom drama film, set in England, directed by Alfred Hitchcock and produced by David O. Selznick. The
screenplay was written by Selznick and an uncredited Ben Hecht, from an adaptation by Alma Reville and James Bridie of the novel by Robert Smythe Hichens. The
film stars Gregory Peck, Ann Todd, Alida Valli, Charles Laughton, Charles Coburn, Ethel Barrymore and Louis Jourdan. It tells of an English barrister who falls
in love with a woman who is accused of murder, and how it affects his relationship with his wife.
</item 2>

<item 3>
All the King's Men (1949 film)
All the King's Men is a 1949 American film noir written, produced, and directed by Robert Rossen. It is based on the Robert Penn Warren novel of the same name.
The triple Oscar-winning production features Broderick Crawford in the role of the ambitious and sometimes ruthless politician, Willie Stark.
</item 3>

<item 4>
Bold Venture
Bold Venture was a syndicated radio series starring Humphrey Bogart and Lauren Bacall that aired from 1951 to 1952. Morton Fine and David Friedkin scripted the
taped series for Bogart's Santana Productions.
</item 4>

<item 5>
Big Stan
Big Stan is a 2007 American prison comedy directed and produced by Rob Schneider, who also starred in the film. The film co-stars Jennifer Morrison, Scott
Wilson and David Carradine. The film also features Henry Gibson in his final role. Although released in some markets during the fall of 2008, it was released
straight to DVD in the U.S. on March 24, 2009. It debuted at number 17 on the DVD rental charts of March 23–30, 2009. On the radio show "Loveline", Schneider
stated that this film will be an "anti-man-raping" film — referring to prison rape.
</item 5>

<item 6>
List of actors nominated for two Academy Awards in the same year
Year (Ceremony) Actor / Actress Category Film title used in nomination Result 1938 (11th) Fay Bainter Best Actress White Banners Nominated Best Supporting
Actress Jezebel Academy Award! Won 1942 (15th) Teresa Wright Best Actress The Pride of the Yankees Nominated Best Supporting Actress Mrs. Miniver Academy Award!
Won 1944 (17th) Barry Fitzgerald Best Actor Going My Way Nominated Best Supporting Actor Academy Award! Won 1982 (55th) Jessica Lange Best Actress Frances
Nominated Best Supporting Actress Tootsie Academy Award! Won 1988 (61st) Sigourney Weaver Best Actress Gorillas in the Mist Nominated Best Supporting Actress
Working Girl Nominated 1992 (65th) Al Pacino Best Actor Scent of a Woman Academy Award! Won Best Supporting Actor Glengarry Glen Ross Nominated 1993 (66th)
Holly Hunter Best Actress The Piano Academy Award!
</item 6>

<item 7>
Griffin Dunne
In 1995, Griffin Dunne was nominated for an Academy Award for Best Live Action Short Film for "Duke of Groove", which he directed and co-wrote. He shared the
nomination with producer Thom Colwell. Along with his producing partner, actress/producer Amy Robinson, he has produced several films including "Baby It's You",
"After Hours", "Running on Empty" and "Game 6" through their company, Double Play Productions.
</item 7>

<item 8>
70th Academy Awards
The winners were announced during the awards ceremony on March 23, 1998. With eleven awards, Titanic tied with Ben - Hur for the most academy awards in Oscar
history. It also became the first film to win Best Picture without a screenplay nomination since 1965's The Sound of Music. Best Actress winner Helen Hunt was
the first performer to win an Oscar while concurrently starring in a television series; Jack Nicholson became the fourth performer to win at least three acting
Oscars. Both won for their roles in As Good as it Gets, making it the seventh film to win both lead acting awards. Nominated for their performances as Rose
DeWitt Bukater in Titanic, Best Actress nominee Kate Winslet and Best Supporting Actress nominee Gloria Stuart became the first pair of actress nominated for
portraying the same character in the same film. At age 87, Stuart also became the oldest performer nominated for a competitive Oscar.
</item 8>

<item 9>
A Hole in the Head
A Hole in the Head (1959) is a DeLuxe Color comedy film, in CinemaScope, directed by Frank Capra, featuring Frank Sinatra, Edward G. Robinson, Eleanor Parker,
Keenan Wynn, Carolyn Jones, Thelma Ritter, Dub Taylor, Ruby Dandridge, Eddie Hodges, and Joi Lansing, and released by United Artists. It was based upon the play
of the same name by Arnold Schulman.
</item 9>

<item 10>
Crime School
Crime School is a 1938 Warner Bros. film directed by Lewis Seiler and starring the Dead End Kids and Humphrey Bogart.
</item 10>
=== END ITEM id=43ed6945370a757c ===
