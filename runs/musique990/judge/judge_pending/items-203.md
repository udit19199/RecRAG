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

=== ITEM id=8ad506b730f6fa24 ===
Gold sentences and facts:
Sentence 0: Paolo Manalo is a Filipino poet who teaches at the College of Arts and Letters, University of the Philippines. For a time he served as the literary editor of the Philippines Free Press.
  Fact 0.0: Paolo Manalo is a Filipino poet.
  Fact 0.1: Paolo Manalo teaches at the College of Arts and Letters, University of the Philippines.
  Fact 0.2: For a time, Paolo Manalo served as the literary editor of the Philippines Free Press.
Sentence 1: ROTC in the Philippines began in 1912 when the Philippine Constabulary commenced with military instruction at the University of the Philippines. The university's Board of Regents then made representations to the United States Department of War through the Governor - General and received the services of a United States Army officer who took on the duties of a professor of Military Science. Through this arrangement, the first official ROTC unit in the Philippines was established in the University of the Philippines on 3 July 1922.
  Fact 1.0: ROTC in the Philippines began in 1912.
  Fact 1.1: ROTC in the Philippines began when the Philippine Constabulary commenced military instruction at the University of the Philippines.
  Fact 1.2: The University of the Philippines' Board of Regents made representations to the United States Department of War through the Governor-General.
  Fact 1.3: The University of the Philippines' Board of Regents received the services of a United States Army officer through this arrangement.
  Fact 1.4: The United States Army officer took on the duties of a professor of Military Science.
  Fact 1.5: The first official ROTC unit in the Philippines was established in the University of the Philippines.
  Fact 1.6: The first official ROTC unit in the Philippines was established on 3 July 1922.

Retrieved items:
<item 1>
Battle of Baguio (1945)
The Battle of Baguio (Filipino: "Labanan sa Baguio" Ilocano: "Gubat ti Baguio") occurred between 21 February and 26 April 1945, and was part of the greater
Luzon campaign during the Allied liberation of the Philippines at the end of World War II. During the battle, American and Philippine forces recaptured the city
of Baguio on the island of Luzon from a Japanese occupation force. One of the last tank engagements of the Philippine campaign took place during the battle.
Baguio later became the scene of the final surrender of Japanese forces in the Philippines in September 1945.
</item 1>

<item 2>
Governor-General of the Philippines
Governor - General of the Philippines Residence Fort San Pedro (1565 -- 1572) Palacio del Gobernador (1572 -- 1863) Malacañang Palace (1863 -- 1945) Mansion
House (1942 -- 1945) Appointer Viceroy of New Spain Monarch of Spain Monarch of Great Britain President of the United States Emperor of Japan Precursor Various,
the barangay system Formation 27 April 1565 First holder Miguel López de Legazpi (under Spain) Dawsonne Drake (under Great Britain) Wesley Merritt (under the
United States) Masaharu Homma (under Japan) Final holder Diego de los Ríos (under Spain) Dawsonne Drake (under Great Britain) Frank Murphy (under the United
States) Tomoyuki Yamashita (under Japan) Abolished 6 October 1945 Succession President of the Philippines
</item 2>

<item 3>
Helmut Schmidt University
The Helmut Schmidt University (), located in Hamburg, Germany, is a German military educational establishment that was founded in 1973 at the initiative of the
then-Federal Minister of Defence, Helmut Schmidt. Originally known as the "University of the Bundeswehr Hamburg" ("Universität der Bundeswehr"), its complete
official name today is "Helmut-Schmidt-Universität/Universität der Bundeswehr Hamburg". Teaching first started in Autumn of 1973. It is one of two universities
that were established by the Bundeswehr to train and educate its future and existing officers.
</item 3>

<item 4>
Battle of Manila Bay
The Battle of Manila Bay took place on 1 May 1898, during the Spanish -- American War. The American Asiatic Squadron under Commodore George Dewey engaged and
destroyed the Spanish Pacific Squadron under Contraalmirante (Rear admiral) Patricio Montojo. The battle took place in Manila Bay in the Philippines, and was
the first major engagement of the Spanish -- American War. The battle was one of the most decisive naval battles in history and marked the end of the Spanish
colonial period in Philippine history.
</item 4>

<item 5>
Philip Hallie
Philip Paul Hallie (1922–1994) was an author, philosopher and professor at Wesleyan University for 32 years. During World War II he served in the US Army. His
degrees were from Harvard, Oxford (where he was a Rhodes Scholar at Jesus College from 1949 to 1951) and Grinnell College.
</item 5>

<item 6>
Lyall Stuart Scott
Lyall Stuart Scott was educated at the High School of Glasgow and Strathallan School, Perthshire; graduating from the University of Glasgow in 1943. Thereafter,
he joined the Royal Army Medical Corps, serving in Italy and Austria, where he was appointed Deputy Assistant Director of Medical Services for the Eighth Army.
</item 6>

<item 7>
Paolo Manalo
Paolo Manalo is a Filipino poet who teaches at the College of Arts and Letters, University of the Philippines. For a time he served as the literary editor of
the Philippines Free Press.
</item 7>

<item 8>
Larry Alcala
He was born on August 18, 1926 to Ernesto Alcala and Elpidia Zarate in Daraga, Albay. Through a scholarship from Manila Times granted by the publisher Ramón
Roces, he obtained a degree of Bachelor of Fine Arts in Painting at the University of the Philippines (UP) in 1950. He became a professor at the same university
from 1951 to 1981. He also received the Australian Cultural Award accompanied by a travel study grant in 1975.
</item 8>

<item 9>
Reserve Officers' Training Corps (Philippines)
ROTC in the Philippines began in 1912 when the Philippine Constabulary commenced with military instruction at the University of the Philippines. The
university's Board of Regents then made representations to the United States Department of War through the Governor - General and received the services of a
United States Army officer who took on the duties of a professor of Military Science. Through this arrangement, the first official ROTC unit in the Philippines
was established in the University of the Philippines on 3 July 1922.
</item 9>

<item 10>
Alexander Military Law Academy
Alexander Military Law Academy () (1867–1917) was an educational institution in Russian Empire that provided military law education for officers of Russian Army
and Fleet. It was established in 1867 and named after his founder, Emperor Alexander II of Russia in 1908. The Academy was situated in St. Petersburg by 96
Moika Embankment, along with many other institutions of military education.
</item 10>
=== END ITEM id=8ad506b730f6fa24 ===

=== ITEM id=67c032c7cbd183e6 ===
Gold sentences and facts:
Sentence 0: Britain's imperialist ambitions can be seen as early as the sixteenth century. In 1599 the British East India Company was established and was chartered by Queen Elizabeth in the following year. With the establishment of trading posts in India, the British were able to maintain strength relative to others empires such as the Portuguese who already had set up trading posts in India. In 1767 political activity caused exploitation of the East India Company causing the plundering of the local economy, almost bringing the company into bankruptcy.
  Fact 0.0: Britain's imperialist ambitions can be seen as early as the sixteenth century.
  Fact 0.1: The British East India Company was established in 1599.
  Fact 0.2: Queen Elizabeth chartered the British East India Company in the following year.
  Fact 0.3: With the establishment of trading posts in India, the British were able to maintain strength relative to other empires such as the Portuguese.
  Fact 0.4: The Portuguese had already set up trading posts in India.
  Fact 0.5: In 1767, political activity caused exploitation of the East India Company.
  Fact 0.6: In 1767, the exploitation of the East India Company caused the plundering of the local economy.
  Fact 0.7: In 1767, the exploitation of the East India Company almost brought the company into bankruptcy.
Sentence 1: After the Indian Rebellion of 1857, the British East India Company, which had ruled much of India, was dissolved, and Britain's possessions and protectorates on the Indian subcontinent were formally incorporated into the British Empire. The Queen had a relatively balanced view of the conflict, and condemned atrocities on both sides. She wrote of "her feelings of horror and regret at the result of this bloody civil war", and insisted, urged on by Albert, that an official proclamation announcing the transfer of power from the company to the state "should breathe feelings of generosity, benevolence and religious toleration". At her behest, a reference threatening the "undermining of native religions and customs" was replaced by a passage guaranteeing religious freedom.
  Fact 1.0: After the Indian Rebellion of 1857, the British East India Company, which had ruled much of India, was dissolved.
  Fact 1.1: After the Indian Rebellion of 1857, Britain's possessions and protectorates on the Indian subcontinent were formally incorporated into the British Empire.
  Fact 1.2: The Queen had a relatively balanced view of the conflict.
  Fact 1.3: The Queen condemned atrocities on both sides.
  Fact 1.4: The Queen wrote of 'her feelings of horror and regret at the result of this bloody civil war'.
  Fact 1.5: The Queen insisted, urged on by Albert, that an official proclamation announcing the transfer of power from the company to the state 'should breathe feelings of generosity, benevolence and religious toleration'.
  Fact 1.6: At the Queen's behest, a reference threatening the 'undermining of native religions and customs' was replaced.
  Fact 1.7: The replacement passage guaranteed religious freedom.

Retrieved items:
<item 1>
Gandhi–Irwin Pact
The Gandhi Irwin Pact was a political agreement signed by Mahatma Gandhi and the then Viceroy of India, Lord Irwin on 5 March 1931 before the second Round Table
Conference in London. Before this, the viceroy Lord Irwin announced in October 1929, a vague offer of 'dominion status' for India in an unspecified future and a
Round Table Conference to discuss a future constitution. The second round table conference which was held in 1931.
</item 1>

<item 2>
Subsidiary alliance
It was framed by Lord Wellesley, British Governor - General in India from 1798 to 1805. Early in his governorship, Wellesley adopted a policy of
non-intervention in the princely states, but he later adopted the policy of forming subsidiary alliances, which played a major role in the expansion of British
rule in India.
</item 2>

<item 3>
Punjab, Pakistan
Maharaja Ranjit Singh's death in the summer of 1839 brought political chaos and the subsequent battles of succession and the bloody infighting between the
factions at court weakened the state. Relationships with neighbouring British territories then broke down, starting the First Anglo-Sikh War; this led to a
British official being resident in Lahore and the annexation in 1849 of territory south of the Satluj to British India. After the Second Anglo-Sikh War in 1849,
the Sikh Empire became the last territory to be merged into British India. In Jhelum 35 British soldiers of HM XXIV regiment were killed by the local resistance
during the Indian Rebellion of 1857.[citation needed]
</item 3>

<item 4>
British Raj
This system of governance was instituted on 28 June 1858, when, after the Indian Rebellion of 1857, the rule of the British East India Company was transferred
to the Crown in the person of Queen Victoria (who, in 1876, was proclaimed Empress of India). It lasted until 1947, when Britain ′ s Indian Empire was
partitioned into two sovereign dominion states: the Dominion of India (later the Republic of India) and the Dominion of Pakistan (later the Islamic Republic of
Pakistan, the eastern part of which, still later, became the People's Republic of Bangladesh). At the inception of the Raj in 1858, Lower Burma was already a
part of British India; Upper Burma was added in 1886, and the resulting union, Burma, was administered as an autonomous province until 1937, when it became a
separate British colony, gaining its own independence in 1948.
</item 4>

<item 5>
History of India
The subsequent Slave dynasty of Delhi managed to conquer large areas of northern India, while the Khilji dynasty conquered most of central India but were
ultimately unsuccessful in conquering and uniting the subcontinent. The Sultanate ushered in a period of Indian cultural renaissance. The resulting
"Indo-Muslim" fusion of cultures left lasting syncretic monuments in architecture, music, literature, religion, and clothing. It is surmised that the language
of Urdu (literally meaning "horde" or "camp" in various Turkic dialects) was born during the Delhi Sultanate period as a result of the intermingling of the
local speakers of Sanskritic Prakrits with immigrants speaking Persian, Turkic, and Arabic under the Muslim rulers. The Delhi Sultanate is the only Indo-Islamic
empire to enthrone one of the few female rulers in India, Razia Sultana (1236–1240).
</item 5>

<item 6>
Nawabs of Bengal and Murshidabad
After the defeat at Battle of Buxar and grant of the Diwani (revenue collection) of Bengal by the then Mughal Emperor Shah Alam II, to the British East India
Company in August 1765 and the appointment of Warren Hastings by the East India Company as their first Governor General of Bengal in 1773, the Nawabs authority
became restricted. By 1773, British East India company asserted much authority and formed the Bengal Presidency over areas ruled by the Nawabs i.e. the Bengal
subah, along with some other regions and abolished the system of Dual Government. In 1793 (during Nawab Mubarak ud - Daulah's reign), the Nizamat (military
power, civil and criminal justice) was abolished, British East India company thus annexed this former Mughal province as part of their empire and took complete
control of the region, and the Nawabs of Bengal became mere pensioners of the British East India Company. All the Diwan offices except the Diwan Ton were also
abolished.
</item 6>

<item 7>
Queen Victoria
After the Indian Rebellion of 1857, the British East India Company, which had ruled much of India, was dissolved, and Britain's possessions and protectorates on
the Indian subcontinent were formally incorporated into the British Empire. The Queen had a relatively balanced view of the conflict, and condemned atrocities
on both sides. She wrote of "her feelings of horror and regret at the result of this bloody civil war", and insisted, urged on by Albert, that an official
proclamation announcing the transfer of power from the company to the state "should breathe feelings of generosity, benevolence and religious toleration". At
her behest, a reference threatening the "undermining of native religions and customs" was replaced by a passage guaranteeing religious freedom.
</item 7>

<item 8>
Indian Rebellion of 1857
In the Punjab, the Sikh princes crucially helped the British by providing both soldiers and support. The large princely states, Hyderabad, Mysore, Travancore,
and Kashmir, as well as the smaller ones of Rajputana, did not join the rebellion, serving the British, in the Governor - General Lord Canning's words, as
``breakwaters in a storm. ''
</item 8>

<item 9>
Indian Rebellion of 1857
After the outbreak of the mutiny in Meerut, the rebels very quickly reached Delhi, whose 81 - year - old Mughal ruler, Bahadur Shah Zafar, they declared the
Emperor of Hindustan. Soon, the rebels had also captured large tracts of the North - Western Provinces and Awadh (Oudh). The East India Company's response came
rapidly as well. With help from reinforcements, Kanpur was retaken by mid-July 1857, and Delhi by the end of September. However, it then took the remainder of
1857 and the better part of 1858 for the rebellion to be suppressed in Jhansi, Lucknow, and especially the Awadh countryside. Other regions of Company
controlled India -- Bengal province, the Bombay Presidency, and the Madras Presidency -- remained largely calm. In the Punjab, the Sikh princes crucially helped
the British by providing both soldiers and support.
</item 9>

<item 10>
Warren Hastings
Warren Hastings (6 December 1732 – 22 August 1818), an English statesman, was the first Governor of the Presidency of Fort William (Bengal), the head of the
Supreme Council of Bengal, and thereby the first "de facto" Governor-General of India from 1774 to 1785. In 1787, he was accused of corruption and impeached,
but after a long trial, he was acquitted in 1795. He was made a Privy Counsellor in 1814.
</item 10>

<item 11>
East India Company
During its first century of operation, the focus of the company was trade, not the building of an empire in India. Company interests turned from trade to
territory during the 18th century as the Mughal Empire declined in power and the East India Company struggled with its French counterpart, the French East India
Company (Compagnie française des Indes orientales) during the Carnatic Wars of the 1740s and 1750s. The battles of Plassey and Buxar, in which the British
defeated the Bengali powers, left the company in control of Bengal and a major military and political power in India. In the following decades it gradually
increased the extent of the territories under its control, controlling the majority of the Indian subcontinent either directly or indirectly via local puppet
rulers under the threat of force by its Presidency armies, much of which were composed of native Indian sepoys.
</item 11>

<item 12>
New Delhi
Calcutta (now Kolkata) was the capital of India during the British Raj until December 1911. Calcutta had become the epicenter of the nationalist movements since
the late nineteenth century led to the Partition of Bengal by then Viceroy of British India Lord Curzon. This created massive political and religious upsurge
including political assassinations of British officials in Calcutta. The anti-colonial sentiments amongst public leading to complete boycott of British goods
forced the colonial government to reunite the Bengal partition and immediate shift of the capital to New Delhi.
</item 12>

<item 13>
Modern history
The Maratha states, following the Anglo-Maratha wars, eventually lost to the British East India Company in 1818 with the Third Anglo-Maratha War. The rule
lasted until 1858, when, after the Indian rebellion of 1857 and consequent of the Government of India Act 1858, the British government assumed the task of
directly administering India in the new British Raj. In 1819 Stamford Raffles established Singapore as a key trading post for Britain in their rivalry with the
Dutch. However, their rivalry cooled in 1824 when an Anglo-Dutch treaty demarcated their respective interests in Southeast Asia. From the 1850s onwards, the
pace of colonization shifted to a significantly higher gear.
</item 13>

<item 14>
Bihar Province
Bihar Province was a province of British India, created in 1936 by the partition of the Bihar and Orissa Province.
</item 14>

<item 15>
Indian Rebellion of 1857
The rebellion began on 10 May 1857 in the form of a mutiny of sepoys of the Company's army in the garrison town of Meerut, 40 miles northeast of Delhi (now Old
Delhi). It then erupted into other mutinies and civilian rebellions, chiefly in the upper Gangetic plain and central India, though incidents of revolt also
occurred farther north and east. The rebellion posed a considerable threat to British power in that region, and was contained only with the rebels' defeat in
Gwalior on 20 June 1858. On 1 November 1858, the British granted amnesty to all rebels not involved in murder, though they did not declare the hostilities
formally to have ended until 8 July 1859.
</item 15>

<item 16>
History of India
Muslim rule started in parts of north India in the 13th century when the Delhi Sultanate was founded in 1206 CE by the Central Asian Turks. The Delhi Sultanate
ruled the major part of northern India in the early 14th century, but declined in the late 14th century when several powerful Hindu states such as the
Vijayanagara Empire, Gajapati Kingdom, Ahom Kingdom, as well as Rajput dynasties and states, such as Mewar dynasty, emerged. The 15th century saw the emergence
of Sikhism. In the 16th century, Mughals came from Central Asia and gradually covered most of India. The Mughal Empire suffered a gradual decline in the early
18th century, which provided opportunities for the Maratha Empire, Sikh Empire and Mysore Kingdom to exercise control over large areas of the subcontinent.
</item 16>

<item 17>
Vaikom Padmanabha Pillai
Vaikom Padmanabha Pillai (1767–1809) was a militia leader and military officer of the Kingdom of Travancore (now roughly the Indian state of Kerala). In 1808 he
led an uprising against British control in Travancore. He was captured in 1809 and hanged for his role in the rebellion.
</item 17>

<item 18>
History of India
The Shunga Empire or Shunga Empire was an ancient Indian dynasty from Magadha that controlled vast areas of the Indian subcontinent from around 187 to 78 BCE.
The dynasty was established by Pushyamitra Shunga, after the fall of the Maurya Empire. Its capital was Pataliputra, but later emperors such as Bhagabhadra also
held court at Besnagar, modern Vidisha in Eastern Malwa. Pushyamitra Shunga ruled for 36 years and was succeeded by his son Agnimitra. There were ten Shunga
rulers. The empire is noted for its numerous wars with both foreign and indigenous powers. They fought battles with the Kalingas, Satavahanas, the Indo-Greeks,
and possibly the Panchalas and Mathuras. Art, education, philosophy, and other forms of learning flowered during this period including small terracotta images,
larger stone sculptures, and architectural monuments such as the Stupa at Bharhut, and the renowned Great Stupa at Sanchi. The Shunga rulers helped to establish
the tradition of royal sponsorship of learning and art.
</item 18>

<item 19>
British Empire
Burma, which had been administered as part of the British Raj, and Sri Lanka gained their independence the following year in 1948. India, Pakistan and Sri Lanka
became members of the Commonwealth, while Burma chose not to join.
</item 19>

<item 20>
Permanent Settlement
The Permanent Settlement was introduced first in Bengal and Bihar, and then in the south district of Madras and Varanasi. The system eventually spread all over
northern India by a series of regulations dated 1 May 1793. These regulations remained in place until the Charter Act of 1833. The other two systems prevalent
in India were The Ryotwari System and The Mahalwari System.
</item 20>

<item 21>
British Empire
The pro-decolonisation Labour government, elected at the 1945 general election and led by Clement Attlee, moved quickly to tackle the most pressing issue facing
the empire: that of Indian independence. India's two major political parties—the Indian National Congress and the Muslim League—had been campaigning for
independence for decades, but disagreed as to how it should be implemented. Congress favoured a unified secular Indian state, whereas the League, fearing
domination by the Hindu majority, desired a separate Islamic state for Muslim-majority regions. Increasing civil unrest and the mutiny of the Royal Indian Navy
during 1946 led Attlee to promise independence no later than 1948. When the urgency of the situation and risk of civil war became apparent, the newly appointed
(and last) Viceroy, Lord Mountbatten, hastily brought forward the date to 15 August 1947. The borders drawn by the British to broadly partition India into Hindu
and Muslim areas left tens of millions as minorities in the newly independent states of India and Pakistan. Millions of Muslims subsequently crossed from India
to Pakistan and Hindus vice versa, and violence between the two communities cost hundreds of thousands of lives.
</item 21>

<item 22>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of two provinces, Bengal and the Punjab, based on district-wise Hindu or Muslim majorities. The boundary demarcating India and
Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil Service, the
railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in the
dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into existence
at midnight on 14 -- 15 August 1947.
</item 22>

<item 23>
Queen Victoria
In 1839, Melbourne resigned after Radicals and Tories (both of whom Victoria detested) voted against a bill to suspend the constitution of Jamaica. The bill
removed political power from plantation owners who were resisting measures associated with the abolition of slavery. The Queen commissioned a Tory, Sir Robert
Peel, to form a new ministry. At the time, it was customary for the prime minister to appoint members of the Royal Household, who were usually his political
allies and their spouses. Many of the Queen's ladies of the bedchamber were wives of Whigs, and Peel expected to replace them with wives of Tories. In what
became known as the bedchamber crisis, Victoria, advised by Melbourne, objected to their removal. Peel refused to govern under the restrictions imposed by the
Queen, and consequently resigned his commission, allowing Melbourne to return to office.
</item 23>

<item 24>
History of India
The empire went into decline thereafter. The Mughals suffered several blows due to invasions from Marathas and Afghans. During the decline of the Mughal Empire,
several smaller states rose to fill the power vacuum and themselves were contributing factors to the decline. In 1737, the Maratha general Bajirao of the
Maratha Empire invaded and plundered Delhi. Under the general Amir Khan Umrao Al Udat, the Mughal Emperor sent 8,000 troops to drive away the 5,000 Maratha
cavalry soldiers. Baji Rao, however, easily routed the novice Mughal general and the rest of the imperial Mughal army fled. In 1737, in the final defeat of
Mughal Empire, the commander-in-chief of the Mughal Army, Nizam-ul-mulk, was routed at Bhopal by the Maratha army. This essentially brought an end to the Mughal
Empire. In 1739, Nader Shah, emperor of Iran, defeated the Mughal army at the Battle of Karnal.
</item 24>

<item 25>
Queen Victoria
Victoria was pleased when Gladstone resigned in 1885 after his budget was defeated. She thought his government was "the worst I have ever had", and blamed him
for the death of General Gordon at Khartoum. Gladstone was replaced by Lord Salisbury. Salisbury's government only lasted a few months, however, and Victoria
was forced to recall Gladstone, whom she referred to as a "half crazy & really in many ways ridiculous old man". Gladstone attempted to pass a bill granting
Ireland home rule, but to Victoria's glee it was defeated. In the ensuing election, Gladstone's party lost to Salisbury's and the government switched hands
again.
</item 25>

<item 26>
1937 Indian provincial elections
The final results of the elections were declared in February 1937. The Indian National Congress emerged in power in eight of the provinces - the three
exceptions being Bengal, Punjab, and Sindh. The All - India Muslim League failed to form the government in any province.
</item 26>

<item 27>
Nawabs of Bengal and Murshidabad
The break - up of the centralised Mughal empire by 1750, led to the creation of numerous semi-independent kingdoms (all provinces of the former Mughal empire).
Nawab Siraj ud - Daulah was defeated by the British forces of Sir Robert Clive in the Battle of Plassey in 1757. Thereafter the Nawab of Bengal became a
``puppet ruler ''depending on military support from British East India company to secure their throne. Siraj - ud - Daulah was replaced by Mir Jaffer. He was
personally led to the throne by Robert Clive, after triumph of the British in the battle. He briefly tried to re-assert his power by allying with the Dutch, but
this plan was ended by the Battle of Chinsurah.
</item 27>

<item 28>
President's rule
The article was used for the first time in Uttar Pradesh 1954. It was also used in the state of Patiala and East Punjab States Union (PEPSU) and during the
Vimochana Samaram to dismiss the democratically elected Communist state government of Kerala on 31 July 1959. In the 1970s and 1980s, it was common for the
central government to dismiss state governments led by opposition parties. The Indira Gandhi regime and post-emergency Janata Party were noted for this
practice. Indira Gandhi's government between 1966 and 1977 is known to have imposed President's rule 39 times in different states. Similarly, the Janata Party
which came to power after the emergency issued President's rule in 9 states which were ruled by Congress.
</item 28>

<item 29>
Indian Rebellion of 1857
After the outbreak of the mutiny in Meerut, the rebels very quickly reached Delhi and declared its 81 - year - old Mughal ruler, Bahadur Shah Zafar, as Emperor
of Hindustan. Soon, they also captured large tracts of the North - Western Provinces and Awadh (Oudh). The East India Company's response came rapidly as well.
With help from reinforcements, Kanpur was retaken by mid-July 1857 and Delhi by the end of September. Even so, it then took the remainder of 1857 and the better
part of 1858 for the rebellion to be suppressed in Jhansi, Lucknow, and especially the Awadh countryside. Other regions of Company - controlled India -- the
Bengal Presidency, the Bombay Presidency and the Madras Presidency -- remained largely calm. In the Punjab, the Sikhs crucially helped the British by providing
both soldiers and support.
</item 29>

<item 30>
East India Company
By 1803, at the height of its rule in India, the British East India company had a private army of about 260,000 -- twice the size of the British Army, with
Indian revenues of £13,464,561, and expenses of £14,017,473. The company eventually came to rule large areas of India with its private armies, exercising
military power and assuming administrative functions. Company rule in India effectively began in 1757 and lasted until 1858, when, following the Indian
Rebellion of 1857, the Government of India Act 1858 led to the British Crown's assuming direct control of the Indian subcontinent in the form of the new British
Raj.
</item 30>

<item 31>
Vernacular Press Act
In British India, the Vernacular Press Act (Act of 1878) was enacted to curtail the freedom of the Indian press and prevent the expression of criticism toward
British policies -- notably, the opposition that had grown with the outset of the Second Anglo - Afghan War (1878 -- 80). The act was proposed by Lord Lytton,
then Viceroy of India, and was unanimously passed by the Viceroy's Council on March 14, 1878. The act excluded English - language publications as it was meant
to control seditious writing in 'publications in Oriental languages' everywhere in the country, except for the South. But the British totally discriminated the
Indian Press.
</item 31>

<item 32>
Indian Rebellion of 1857
Almost from the moment the first sepoys mutinied in Meerut, the nature and the scope of the Indian Rebellion of 1857 has been contested and argued over.
Speaking in the House of Commons in July 1857, Benjamin Disraeli labelled it a 'national revolt' while Lord Palmerston, the Prime Minister, tried to downplay
the scope and the significance of the event as a 'mere military mutiny'. Reflecting this debate, an early historian of the rebellion, Charles Ball, used the
word mutiny in his title, but labelled it a 'struggle for liberty and independence as a people' in the text. Historians remain divided on whether the rebellion
can properly be considered a war of Indian independence or not, although it is popularly considered to be one in India. Arguments against include:
</item 32>

<item 33>
British Raj
The British Raj (/ rɑːdʒ /; from rāj, literally, ``rule ''in Hindustani) was the rule by the British Crown in the Indian subcontinent between 1858 and 1947. The
rule is also called Crown rule in India, or direct rule in India. The region under British control was commonly called British India or simply India in
contemporaneous usage, and included areas directly administered by the United Kingdom, which were collectively called British India, and those ruled by
indigenous rulers, but under British tutelage or paramountcy, and called the princely states. The de facto political amalgamation was also called the Indian
Empire and after 1876 issued passports under that name. As India, it was a founding member of the League of Nations, a participating nation in the Summer
Olympics in 1900, 1920, 1928, 1932, and 1936, and a founding member of the United Nations in San Francisco in 1945.
</item 33>

<item 34>
Governor-General of India
Viceroy and Governor - General of India Standard of the Governor - General Louis Mountbatten, the last Viceroy of India & the first Governor - General during
the dominion period Style His Excellency Residence Viceroy's House Appointer East India Company (to 1858) Emperor of India (from 1858) Formation 20 October 1774
First holder Warren Hastings Final holder Chakravarthi Rajagopalachari Abolished 26 January 1950
</item 34>

<item 35>
List of governors-general of India
After the Indian Rebellion of 1857, the company rule was brought to an end, and the British India along with princely states came under the direct rule of the
Crown. The Government of India Act 1858 created the office of Secretary of State for India in 1858 to oversee the affairs of India, which was advised by a new
Council of India with 15 members (based in London). The existing Council of Four was formally renamed as the Council of Governor General of India or Executive
Council of India. The Council of India was later abolished by Government of India Act 1935.
</item 35>

<item 36>
Partition of Bengal (1905)
Due to these political protests, the two parts of Bengal were reunited on 12 December 1911. A new partition which divided the province on linguistic, rather
than religious grounds followed, with the Hindi, Oriya and Assamese areas separated to form separate administrative units: Bihar and Orissa Province was created
to the west, and Assam Province to the east. The administrative capital of British India was moved from Calcutta to New Delhi as well.
</item 36>

<item 37>
Partition of India
Abul Kalam Azad expressed concern over the likelihood of violent riots, to which Mountbatten replied:At least on this question I shall give you complete
assurance. I shall see to it that there is no bloodshed and riot. I am a soldier and not a civilian. Once the partition is accepted in principle, I shall issue
orders to see that there are no communal disturbances anywhere in the country. If there should be the slightest agitation, I shall adopt the sternest measures
to nip the trouble in the bud. Jagmohan has stated that this and what followed shows the "glaring" "failure of the government machinery".On 3 June 1947, the
partition plan was accepted by the Congress Working Committee. Boloji states that in Punjab there were no riots but there was communal tension, while Gandhi was
reportedly isolated by Nehru and Patel and observed maun vrat (day of silence). Mountbatten visited Gandhi and said he hoped that he would not oppose the
partition, to which Gandhi wrote the reply: "Have I ever opposed you?
</item 37>

<item 38>
History of India
After this victory, Nader captured and sacked Delhi, carrying away many treasures, including the Peacock Throne. The Mughal dynasty was reduced to puppet rulers
by 1757. The remnants of the Mughal dynasty were finally defeated during the Indian Rebellion of 1857, also called the 1857 War of Independence, and the remains
of the empire were formally taken over by the British while the Government of India Act 1858 let the British Crown assume direct control of India in the form of
the new British Raj.
</item 38>

<item 39>
Monarchy of the United Kingdom
In 1714, Queen Anne was succeeded by her second cousin, and Sophia's son, George I, Elector of Hanover, who consolidated his position by defeating Jacobite
rebellions in 1715 and 1719. The new monarch was less active in government than many of his British predecessors, but retained control over his German kingdoms,
with which Britain was now in personal union. Power shifted towards George's ministers, especially to Sir Robert Walpole, who is often considered the first
British prime minister, although the title was not then in use. The next monarch, George II, witnessed the final end of the Jacobite threat in 1746, when the
Catholic Stuarts were completely defeated. During the long reign of his grandson, George III, Britain's American colonies were lost, the former colonies having
formed the United States of America, but British influence elsewhere in the world continued to grow, and the United Kingdom of Great Britain and Ireland was
created by the Acts of Union 1800.
</item 39>

<item 40>
Rajasinha II of Kandy
Rajasimha II, also known as Rajasingha II (pre coronation, Prince Mahastana), was a Sinhalese King, reigned 1629 – 6 December 1687; third king of the kingdom of
Kandy in Sri Lanka. Rajasingha requested Dutch aid to help expel the Portuguese from the island, which they successfully did in 1656. By this time however it
had become clear to the Kandyans that the Dutch not only intended to expel the Portuguese but to replace them as the major colonial power on the island, and
from 1645 onwards Rajasingha was engaged in sporadic warfare with his erstwhile allies.
</item 40>

<item 41>
Henry Havelock
Major General Sir Henry Havelock KCB (5 April 1795 – 24 November 1857) was a British general who is particularly associated with India and his recapture of
Cawnpore during the Indian Rebellion of 1857 (First War of Independence, Sepoy Mutiny).
</item 41>

<item 42>
Governor-General of India
Viceroy and Governor - General of India Standard of the Governor - General Louis Mountbatten, the last Viceroy of India & the first governor - general during
the dominion period Style His Excellency Residence Viceroy's House Appointer East India Company (to 1858) Monarch of India (from 1858) Formation 20 October 1774
First holder Warren Hastings Final holder Chakravarthi Rajagopalachari Abolished 26 January 1950
</item 42>

<item 43>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of three provinces, Assam, Bengal and the Punjab, based on district - wide Hindu or Muslim majorities. The boundary demarcating
India and Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil
Service, the railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in
the dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into
existence at midnight on 14 -- 15 August 1947.
</item 43>

<item 44>
Arthur William Garnett
Arthur William Garnett (1829–1861) was an English military and civil engineer in India from the time of the Second Anglo-Sikh War until just after the Indian
Rebellion of 1857.
</item 44>

<item 45>
Modern history
The development of New Imperialism saw the conquest of nearly all eastern hemisphere territories by colonial powers. The commercial colonization of India
commenced in 1757, after the Battle of Plassey, when the Nawab of Bengal surrendered his dominions to the British East India Company, in 1765, when the Company
was granted the diwani, or the right to collect revenue, in Bengal and Bihar, or in 1772, when the Company established a capital in Calcutta, appointed its
first Governor-General, Warren Hastings, and became directly involved in governance.
</item 45>

<item 46>
Quit India Movement
The Quit India Movement or the India August Movement, was a movement launched at the Bombay session of the All - India Congress Committee by Mahatma Gandhi on 8
August 1942, during World War II, demanding an end to British Rule of India. The Cripps Mission had failed, and on 8 August 1942, Gandhi made a call to Do or
Die in his Quit India speech delivered in Bombay at the Gowalia Tank Maidan. The All - India Congress Committee launched a mass protest demanding what Gandhi
called ``An Orderly British Withdrawal ''from India. Even though it was wartime, the British were prepared to act. Almost the entire leadership of the INC was
imprisoned without trial within hours of Gandhi's speech. Most spent the rest of the war in prison and out of contact with the masses. The British had the
support of the Viceroy's Council (which had a majority of Indians), of the All India Muslim League, the princely states, the Indian Imperial Police, the British
Indian Army and the Indian Civil Service. Many Indian businessmen profiting from heavy wartime spending did not support the Quit India Movement.
</item 46>

<item 47>
Secretary of State for India
The Secretary of State for India or India Secretary was the British Cabinet minister and the political head of the India Office responsible for the governance
of the British Raj (India), Aden, and Burma. The post was created in 1858 when the East India Company's rule in Bengal ended and India except for the Princely
States was brought under the direct administration of the government in London, beginning the official colonial period under the British Empire.
</item 47>

<item 48>
William Stephen Raikes Hodson
William Stephen Raikes Hodson (19 March 1821 – 11 March 1858) was a British leader of irregular light cavalry during the Indian Rebellion of 1857, commonly
referred to as the Indian Mutiny or the Sepoy Mutiny. He was known as "Hodson of Hodson's Horse".
</item 48>

<item 49>
Indian Rebellion of 1857
In the Punjab, the Sikhs crucially helped the British by providing both soldiers and support. The large princely states (Hyderabad, Mysore, Travancore, and
Kashmir), as well as the smaller ones of Rajputana, did not join the rebellion, serving the British, in the words of Governor - General Lord Canning, as
``breakwaters in a storm. ''
</item 49>

<item 50>
Governor-General of India
Upon independence in August 1947, the title of Viceroy was abolished. The representative of the British Sovereign became known once again as the Governor -
General. C. Rajagopalachari became the only Indian Governor - General. However, once India acquired independence, the Governor - General's role became almost
entirely ceremonial, with power being exercised on a day - to - day basis by the Indian cabinet. After the nation became a republic in 1950, the President of
India continued to perform the same functions.
</item 50>
=== END ITEM id=67c032c7cbd183e6 ===

=== ITEM id=5b06aa60103ffab0 ===
Gold sentences and facts:
Sentence 0: Never Too Loud is the fourth studio album by Canadian hard rock band Danko Jones. It was recorded at Studio 606 in Los Angeles, with the Grammy Award winning record producer Nick Raskulinecz.
  Fact 0.0: Never Too Loud is the fourth studio album by Canadian hard rock band Danko Jones.
  Fact 0.1: Never Too Loud was recorded at Studio 606 in Los Angeles.
  Fact 0.2: Never Too Loud was recorded with Grammy Award winning record producer Nick Raskulinecz.
Sentence 1: Danko Jones is a Canadian rock trio from Toronto, Ontario. The band consists of Danko Jones (vocals/guitar), John 'JC' Calabrese (bass guitar) and Rich Knox (drums). The band's rock music includes elements of punk and they are known for their humorous lyrics and energetic live shows.
  Fact 1.0: Danko Jones is a Canadian rock trio from Toronto, Ontario.
  Fact 1.1: The band Danko Jones consists of Danko Jones (vocals/guitar), John 'JC' Calabrese (bass guitar) and Rich Knox (drums).
  Fact 1.2: The band's rock music includes elements of punk.
  Fact 1.3: The band Danko Jones is known for its humorous lyrics.
  Fact 1.4: The band Danko Jones is known for its energetic live shows.
Sentence 2: Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada, that is now a historic house museum and landmark. It was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt. The architect was E. J. Lennox, who designed several other city landmarks. Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
  Fact 2.0: Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada.
  Fact 2.1: Casa Loma is now a historic house museum and landmark.
  Fact 2.2: Casa Loma was constructed from 1911 to 1914.
  Fact 2.3: Casa Loma was constructed as a residence for financier Sir Henry Pellatt.
  Fact 2.4: The architect of Casa Loma was E. J. Lennox.
  Fact 2.5: E. J. Lennox designed several other city landmarks.
  Fact 2.6: Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.

Retrieved items:
<item 1>
Tenement (band)
Tenement is a three piece rock band from Appleton, Wisconsin formed in 2006. They are often associated with the American hardcore punk scene. Their recorded
output has been described as everything from "noise pop" to "fuzz punk", while in a live setting they are often known for experimentation, improvisation, and
high-energy performance. The visual art of singer/guitarist Amos Pitsch is associated with most of their records, as well as several records by other notable
punk and hardcore bands. In 2016, they were included in "Rolling Stone's" "10 Great Modern Punk Bands".
</item 1>

<item 2>
Baynard's Castle
Baynard's Castle refers to buildings on two neighbouring sites in the City of London, between where Blackfriars station and St Paul's Cathedral now stand. The
first was a Norman fortification constructed by Ralph Baynard and demolished by King John in 1213. The second was a medieval palace built a short distance to
the southeast and destroyed in the Great Fire of London in 1666. According to Sir Walter Besant, "There was no house in [London] more interesting than this".
The original castle was built at the point where the old Roman walls and River Fleet met the River Thames, just east of what is now Blackfriars station. The
Norman castle stood for over a century before being demolished by King John in 1213. It appears to have been rebuilt after the barons' revolt, but the site was
sold in 1276 to form the precinct of the great priory of Blackfriars.
</item 2>

<item 3>
Living Loud
Living Loud was a recording project featuring bass player and songwriter Bob Daisley, Uriah Heep drummer Lee Kerslake, guitarist Steve Morse of Deep Purple and
Cold Chisel singer Jimmy Barnes. Deep Purple keyboards player Don Airey made a guest appearance.
</item 3>

<item 4>
Never Too Loud
Never Too Loud is the fourth studio album by Canadian hard rock band Danko Jones. It was recorded at Studio 606 in Los Angeles, with the Grammy Award winning
record producer Nick Raskulinecz.
</item 4>

<item 5>
Richmond, Virginia
From earliest days, Virginia, and Richmond in particular, have welcomed live theatrical performances. From Lewis Hallam's early productions of Shakespeare in
Williamsburg, the focus shifted to Richmond's antebellum prominence as a main colonial and early 19th century performance venue for such celebrated American and
English actors as William Macready, Edwin Forrest, and the Booth family. In the 20th century, Richmonders' love of theater continued with many amateur troupes
and regular touring professional productions. In the 1960s a small renaissance or golden age accompanied the growth of professional dinner theaters and the
fostering of theater by the Virginia Museum, reaching a peak in the 1970s with the establishment of a resident Equity company at the Virginia Museum Theater
(now the Leslie Cheek) and the birth of Theatre IV, a company that continues to this day.
</item 5>

<item 6>
Naked City (band)
Naked City was an avant-garde music group led by saxophonist and composer John Zorn. Active primarily in New York City from 1988 to 1993, Naked City was
initiated by Zorn as a "composition workshop" to test the limits of composition (and improvisation) in a traditional rock band lineup. Their music incorporated
elements of jazz, surf, progressive rock, classical, heavy metal, grindcore, country, punk rock, and other genres.
</item 6>

<item 7>
Dark Castle Entertainment
Dark Castle Entertainment is an American film production label and a division of Silver Pictures, a production house formerly affiliated with Warner Bros. It
was formed in 1999 by Joel Silver, Robert Zemeckis, and Gilbert Adler. Susan Downey was the Vice President of Development until February 2009, a term running
congruent to her tenure as a VP of Production at parent company Silver Pictures.
</item 7>

<item 8>
Bellver Castle
In 1931, the Spanish Second Republic gave the castle to the city of Palma, along with the forest surrounding it. It became a museum in 1932, being restored in
1976 to become the city's History museum. Thanks to the parking lot and road built next to the castle, it currently welcomes a great number of visitors. The
main yard is the seat to many different public ceremonies, such as protocollary and cultural acts, and concerts. Due to its location and visibility from the sea
or any other point of the city, it has become one the city's symbols.
</item 8>

<item 9>
Central Park Brass
Central Park Brass is a performing Quintet formed in 2002 to play an annual series of brass chamber music concerts in New York City’s Central Park.
</item 9>

<item 10>
America's Got Talent
During seasons one through six (2006 -- 11), the live shows were filmed at Stage 36 of CBS Television City in Los Angeles. In season seven (2012), the live
shows were held at the New Jersey Performing Arts Center in Newark. From seasons eight through ten (2013 -- 15), live performances were held at Radio City Music
Hall in New York. From season eleven (2016) onwards the live shows are being held at the Dolby Theatre.
</item 10>

<item 11>
Bluebeard's Castle
Bluebeard's Castle (; literally: "The Blue-Bearded Duke's Castle") is a one-act expressionist opera by Hungarian composer Béla Bartók. The libretto was written
by Béla Balázs, a poet and friend of the composer, and is written in Hungarian, based on the French literary tale "La Barbe bleue" by Charles Perrault. The
opera lasts only a little over an hour and there are only two singing characters onstage: Bluebeard (), and his new wife Judith (); the two have just eloped and
Judith is coming home to Bluebeard's castle for the first time.
</item 11>

<item 12>
Stirling City Choir
Stirling City Choir was formed in 1951 as Stirling Choral Union. It is a large mixed voice choir based in Stirling, Scotland, which has performed a variety of
mainstream choral works as well as original compositions by members of the choir.
</item 12>

<item 13>
Winhill/Losehill
Winhill/Losehill is a Swedish six-member musical band from Umeå, Sweden led by vocalist Jonas Svennem Lundberg. The band's name is taken from two mountains
located in the English village of Hope, Derbyshire, namely Win Hill and Lose Hill. It is a tribute to the location where Jonas Svennem Lundberg took part in a
folk music camp at a younger age.
</item 13>

<item 14>
Valencia
World-renowned (and city-born) architect Santiago Calatrava produced the futuristic City of Arts and Sciences (Ciutat de les Arts i les Ciències), which
contains an opera house/performing arts centre, a science museum, an IMAX cinema/planetarium, an oceanographic park and other structures such as a long covered
walkway and restaurants. Calatrava is also responsible for the bridge named after him in the centre of the city. The Music Palace (Palau De La Música) is
another noteworthy example of modern architecture in Valencia.
</item 14>

<item 15>
Sons of the Never Wrong
The Sons of the Never Wrong is a Chicago-based singer/songwriter folk music trio founded in 1992. Current band members are Bruce Roper, Deborah Lader (since
1998), and Sue Demel.
</item 15>

<item 16>
Terringzean Castle, East Ayrshire
Terringzean Castle, also Taringzean, pronounced 'Tringan', is a Category B listed castle ruin lying above the River Lugar and the Terringzean Holm in the
policies of Dumfries House, Parish of Cumnock, Scotland. The name Craufordstone or Craufurdstoun, has also been used, echoing that it and these lands originally
belonged to the Crawfords, as did Lefnoreis Castle or Lochnorris Castle which once stood near the site of the Dumfries House stables.
</item 16>

<item 17>
Pythian Castle Lodge
The Pythian Castle Lodge, also known as Crystal Palace, in Milwaukee, Wisconsin, United States, was built in 1927. It was listed on the National Register of
Historic Places in 1988.
</item 17>

<item 18>
The Little Orchestra Society
The Little Orchestra Society is an American orchestra based at 330 West 42nd Street, 12th Floor, in New York City. It was founded in 1947 by Thomas Scherman,
who served as its conductor until his death in 1979. From 1979 to 2011 the Orchestra was led by Dino Anagnost. Its membership has ranged between 45 and 60
musicians. The orchestra's name is borrowed from The Little Orchestra of London, which was formed by Felix Mendelssohn during the Bach Revival. In 2013, the
Orchestra named James Judd its new Music Director.
</item 18>

<item 19>
Pidhirtsi Castle
Pidhirtsi Castle (; ) is a residential castle-fortress located in the village of Pidhirtsi in Lviv Oblast (province) western Ukraine, located eighty kilometers
east of Lviv. It was constructed by Guillaume Le Vasseur de Beauplan between 1635–1640 by order of the Polish-Lithuanian Commonwealth's Grand Crown Hetman
Stanisław Koniecpolski, on the place of the older fortress. The castle was then part of the Kingdom of Poland and it is regarded as the most valuable of
palace-garden complexes in the eastern borderlands (Kresy Wschodnie) of the former Polish-Lithuanian Commonwealth.
</item 19>

<item 20>
Ben Castle
Ben Castle (born 1973) is a British jazz musician, the younger son of television presenter and entertainer Roy Castle (1932–1994) and his wife Fiona (born
1940). He placed first in the Jazz category of the 2003 International Songwriting Competition with his song "The Heckler".
</item 20>
=== END ITEM id=5b06aa60103ffab0 ===

=== ITEM id=72469fd473996600 ===
Gold sentences and facts:
Sentence 0: Rosaline Patricia Irorefe Bozimo (born 1 January 1946) is a Nigerian lawyer who was appointed Chief Justice of Delta State with effect from 23 March 2003. She retired on 1 January 2011 and was succeeded by Honorable Justice Abiodun Smith.
  Fact 0.0: Rosaline Patricia Irorefe Bozimo was born on 1 January 1946.
  Fact 0.1: Rosaline Patricia Irorefe Bozimo is a Nigerian lawyer.
  Fact 0.2: Rosaline Patricia Irorefe Bozimo was appointed Chief Justice of Delta State with effect from 23 March 2003.
  Fact 0.3: Rosaline Patricia Irorefe Bozimo retired on 1 January 2011.
  Fact 0.4: Rosaline Patricia Irorefe Bozimo was succeeded by Honorable Justice Abiodun Smith.
Sentence 1: Tebesa Nemine (born 8 February 1986 in Delta State, Nigeria) is a competitive swimmer from Nigeria and an aspiring Olympian. He is best known for winning 12 gold medals and one silver medal at the KADA 2009 Nigerian National Sports Festival in Kaduna.
  Fact 1.0: Tebesa Nemine was born on 8 February 1986 in Delta State, Nigeria.
  Fact 1.1: Tebesa Nemine is a competitive swimmer from Nigeria.
  Fact 1.2: Tebesa Nemine is an aspiring Olympian.
  Fact 1.3: Tebesa Nemine is best known for winning 12 gold medals at the KADA 2009 Nigerian National Sports Festival in Kaduna.
  Fact 1.4: Tebesa Nemine is best known for winning one silver medal at the KADA 2009 Nigerian National Sports Festival in Kaduna.

Retrieved items:
<item 1>
Jasti Chelameswar
Jasti Chelameswar (born 23 June 1953) was a judge of the Supreme Court of India. He retired on 22 June 2018 as the second most senior Supreme court judge.
Earlier, he was the Chief Justice of the High Court of Kerala and Gauhati High Court. He was also one of the 4 judges who held a controversial press conference
against the Chief Justice of India, Dipak Misra.
</item 1>

<item 2>
Bart Magunda Katureebe
Bart Magunda Katureebe is a Ugandan judge and the Chief Justice of Uganda. He was appointed to that position on 5 March 2015. Before that, he was a justice of
the Supreme Court of Uganda.
</item 2>

<item 3>
Chief Judge of Rivers State
As of 2016, Adama Lamikanra is currently the acting Chief Judge of Rivers State. She is preceded by Daisy W. Okocha, the first woman to ever serve in that
office.
</item 3>

<item 4>
Nigeria
The new head of state, Ibrahim Babangida, declared himself president and commander in chief of the armed forces and the ruling Supreme Military Council. He set
1990 as the official deadline for a return to democratic governance. Babangida's tenure was marked by a flurry of political activity: he instituted the
International Monetary Fund's Structural Adjustment Program (SAP) to aid in the repayment of the country's crushing international debt, which most federal
revenue was dedicated to servicing. He enrolled Nigeria in the Organisation of the Islamic Conference, which aggravated religious tensions in the country.
</item 4>

<item 5>
Tebesa Nemine
Tebesa Nemine (born 8 February 1986 in Delta State, Nigeria) is a competitive swimmer from Nigeria and an aspiring Olympian. He is best known for winning 12
gold medals and one silver medal at the KADA 2009 Nigerian National Sports Festival in Kaduna.
</item 5>

<item 6>
Rosaline Bozimo
Rosaline Patricia Irorefe Bozimo (born 1 January 1946) is a Nigerian lawyer who was appointed Chief Justice of Delta State with effect from 23 March 2003. She
retired on 1 January 2011 and was succeeded by Honorable Justice Abiodun Smith.
</item 6>

<item 7>
R. Banumathi
R. Banumathi (born 20 July 1955) is a judge of the Supreme Court of India. She is from Tamil Nadu and the sixth woman to be a Judge of the Indian Supreme Court.
Earlier, she had served as the Chief Justice of Jharkhand High Court and judge at Madras High Court.
</item 7>

<item 8>
Punjab and Haryana High Court
Designation Name Court No Chief Justice Krishna Murari Justice Ajay Kumar Mittal Justice Surya Kant Justice T.P.S. Mann Justice Mahesh Grover Justice Rajesh
Bindal 7 Justice M.M. Singh Bedi 8 Justice A.B. Chaudhari 9 Justice Rakesh Kumar Jain 13 Justice Jaswant Singh 14 Justice Daya Chaudhary 10 Justice Rajan Gupta
50 Justice Ajay Tewari 29 Justice Jitendra Chauhan 12 Justice Augustine George Masih 51 Justice Ritu Bahri 22 Justice Rajiv Narain Raina 25 Justice Tejinder
Singh Dhindsa 53 Justice Gurmeet Singh Sandhawalia 15 Justice Rekha Mittal 21 Justice Inderjit Singh 63 Justice Amol Rattan Singh 55 Justice Anita Chaudhry 58
Justice Fateh Deep Singh 16 Justice Jaspal Singh 23 Justice Surinder Gupta 19 Justice Sudip Ahluwalia 52 Justice Harinder Singh Sidhu 17 Justice Arun Palli 26
Justice Kuldip Singh 20 Justice Lisa Gill 61 Justice B.S.
</item 8>

<item 9>
Chief Justice of the United States
The Chief Justice of the United States is the chief judge of the Supreme Court of the United States. As such, he is head of the United States federal court
system, which functions as the judicial branch of the nation's federal government. The Chief Justice is one of nine Supreme Court justices; the other eight have
the title Associate Justice.
</item 9>

<item 10>
Friday Osanebi
Friday Ossai Osanebi (born August 7, 1980) is a Nigerian and a member of the Delta State House of Assembly the Lawmaker representing Ndokwa East Local
Government Constituency in the State House of Assembly.
</item 10>
=== END ITEM id=72469fd473996600 ===

=== ITEM id=02bfd05146da7e11 ===
Gold sentences and facts:
Sentence 0: Crockett County is the name of two counties in the United States, both named for frontiersman and politician Davy Crockett:
  Fact 0.0: Crockett County is the name of two counties in the United States.
Sentence 1: John Crockett (circa 1753 – after 1802) was an American frontiersman and soldier, and the father of David "Davy" Crockett.
  Fact 1.0: John Crockett (circa 1753 – after 1802) was an American frontiersman and soldier.
  Fact 1.1: John Crockett was the father of David 'Davy' Crockett.

Retrieved items:
<item 1>
Alamo, Tennessee
Alamo is a town in Crockett County, Tennessee. Its population was 2,461 at the time of the 2010 U.S. Census. Alamo, for historical reasons, is the county seat
of Crockett County (see Davy Crockett and the Alamo). Alamo is located in the central part of West Tennessee, about 30 miles from the Mississippi River.
</item 1>

<item 2>
Crawford High School (Texas)
Crawford High School is a 2A high school located in Crawford, Texas (USA). It is part of the Crawford Independent School District located in northwestern
McLennan County. In 2011, the school was rated "Recognized" by the Texas Education Agency.
</item 2>

<item 3>
John Crockett (frontiersman)
John Crockett (circa 1753 – after 1802) was an American frontiersman and soldier, and the father of David "Davy" Crockett.
</item 3>

<item 4>
John Doby Kennedy
John Doby Kennedy (January 5, 1840 – April 14, 1896) was a general in the Confederate States Army during the American Civil War, as well as a post-war planter,
attorney, politician, and the 57th Lieutenant Governor of South Carolina serving under Governor Johnson Hagood.
</item 4>

<item 5>
List of My Name Is Earl characters
Carlton Hickey (played by Beau Bridges) is Earl and Randy's father. He first appears in ``Cost Dad the Election ''where he had run for mayor but lost because of
Earl's shenanigans that got the latter arrested. He originally ran for mayor because of the airport flight path was directed over his residential area, causing
his entire house to vibrate several times a day, which angers him very much. He is sorely disappointed in his sons and refused to have anything to do with Earl.
However, he gradually realizes his son's efforts to improve his life were sincere and he and Earl are able to mend their relationship. In the episode`` Dad's
Car'', he says that he had originally planned to name Earl after himself, but had put in an extra loop on the ``C ''when using cursive writing on the birth
certificate.
</item 5>

<item 6>
Felix Ives Batson
Born in Dickson County, Tennessee, he later moved to Clarksville, Arkansas and established a law practice. He was admitted to the bar in 1841 and was one of the
first attorneys in Johnson County. From 1853 to 1858 he was a circuit judge for the Fourth Judicial Circuit of Arkansas. In 1858 he served as a justice of the
Arkansas Supreme Court, a position he resigned in 1860. Batson as a delegate to Arkansas Secession Convention prior to the Civil War in 1861 and voted for
secession. During the American Civil War, he represented the First Congressional District of northwest Arkansas in the First Confederate Congress and the Second
Confederate Congress House of Representatives. Batson defeated well known Arkansas politician Hugh French Thomason to win election in November 1861.
</item 6>

<item 7>
George Crockett Strong
George Crockett Strong (October 16, 1832 – July 30, 1863) was a Union brigadier general in the American Civil War.
</item 7>

<item 8>
Joseph Crockett
Joseph "Joe" William Crockett (February 16, 1905 – July 11, 2001) was an American sport shooter who competed in the 1924 Summer Olympics.
</item 8>

<item 9>
Davy Crockett (1910 film)
Davy Crockett is a 1910 American silent starring Hobart Bosworth as Davy Crockett, with Betty Harte and Tom Santschi. The film was directed by Francis Boggs and
distributed by Selig Polyscope Co. It was commercially released in the United States. With a storyline similar to the 1909 "Davy Crockett – In Hearts United",
this fictional account of Crockett's life has him rescuing his lady love from marrying his rival. The movie ends with Crockett and his girlfriend riding off
together.
</item 9>

<item 10>
Crockett County
Crockett County is the name of two counties in the United States, both named for frontiersman and politician Davy Crockett:
</item 10>
=== END ITEM id=02bfd05146da7e11 ===
