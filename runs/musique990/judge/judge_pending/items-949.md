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

This file has 6 items.

=== ITEM id=ff54e4ca8d5d4315 ===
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
Governor-General of India
Viceroy and Governor - General of India Standard of the Governor - General Louis Mountbatten, the last Viceroy of India & the first governor - general during
the dominion period Style His Excellency Residence Viceroy's House Appointer East India Company (to 1858) Monarch of India (from 1858) Formation 20 October 1774
First holder Warren Hastings Final holder Chakravarthi Rajagopalachari Abolished 26 January 1950
</item 1>

<item 2>
Indian Rebellion of 1857
In the Punjab, the Sikh princes crucially helped the British by providing both soldiers and support. The large princely states, Hyderabad, Mysore, Travancore,
and Kashmir, as well as the smaller ones of Rajputana, did not join the rebellion, serving the British, in the Governor - General Lord Canning's words, as
``breakwaters in a storm. ''
</item 2>

<item 3>
East India Company
By 1803, at the height of its rule in India, the British East India company had a private army of about 260,000 -- twice the size of the British Army, with
Indian revenues of £13,464,561, and expenses of £14,017,473. The company eventually came to rule large areas of India with its private armies, exercising
military power and assuming administrative functions. Company rule in India effectively began in 1757 and lasted until 1858, when, following the Indian
Rebellion of 1857, the Government of India Act 1858 led to the British Crown's assuming direct control of the Indian subcontinent in the form of the new British
Raj.
</item 3>

<item 4>
President's rule
The article was used for the first time in Uttar Pradesh 1954. It was also used in the state of Patiala and East Punjab States Union (PEPSU) and during the
Vimochana Samaram to dismiss the democratically elected Communist state government of Kerala on 31 July 1959. In the 1970s and 1980s, it was common for the
central government to dismiss state governments led by opposition parties. The Indira Gandhi regime and post-emergency Janata Party were noted for this
practice. Indira Gandhi's government between 1966 and 1977 is known to have imposed President's rule 39 times in different states. Similarly, the Janata Party
which came to power after the emergency issued President's rule in 9 states which were ruled by Congress.
</item 4>

<item 5>
Punjab, Pakistan
Maharaja Ranjit Singh's death in the summer of 1839 brought political chaos and the subsequent battles of succession and the bloody infighting between the
factions at court weakened the state. Relationships with neighbouring British territories then broke down, starting the First Anglo-Sikh War; this led to a
British official being resident in Lahore and the annexation in 1849 of territory south of the Satluj to British India. After the Second Anglo-Sikh War in 1849,
the Sikh Empire became the last territory to be merged into British India. In Jhelum 35 British soldiers of HM XXIV regiment were killed by the local resistance
during the Indian Rebellion of 1857.[citation needed]
</item 5>

<item 6>
Indian Rebellion of 1857
The rebellion began on 10 May 1857 in the form of a mutiny of sepoys of the Company's army in the garrison town of Meerut, 40 miles northeast of Delhi (now Old
Delhi). It then erupted into other mutinies and civilian rebellions, chiefly in the upper Gangetic plain and central India, though incidents of revolt also
occurred farther north and east. The rebellion posed a considerable threat to British power in that region, and was contained only with the rebels' defeat in
Gwalior on 20 June 1858. On 1 November 1858, the British granted amnesty to all rebels not involved in murder, though they did not declare the hostilities
formally to have ended until 8 July 1859.
</item 6>

<item 7>
Indian Rebellion of 1857
After the outbreak of the mutiny in Meerut, the rebels very quickly reached Delhi and declared its 81 - year - old Mughal ruler, Bahadur Shah Zafar, as Emperor
of Hindustan. Soon, they also captured large tracts of the North - Western Provinces and Awadh (Oudh). The East India Company's response came rapidly as well.
With help from reinforcements, Kanpur was retaken by mid-July 1857 and Delhi by the end of September. Even so, it then took the remainder of 1857 and the better
part of 1858 for the rebellion to be suppressed in Jhansi, Lucknow, and especially the Awadh countryside. Other regions of Company - controlled India -- the
Bengal Presidency, the Bombay Presidency and the Madras Presidency -- remained largely calm. In the Punjab, the Sikhs crucially helped the British by providing
both soldiers and support.
</item 7>

<item 8>
Queen Victoria
After the Indian Rebellion of 1857, the British East India Company, which had ruled much of India, was dissolved, and Britain's possessions and protectorates on
the Indian subcontinent were formally incorporated into the British Empire. The Queen had a relatively balanced view of the conflict, and condemned atrocities
on both sides. She wrote of "her feelings of horror and regret at the result of this bloody civil war", and insisted, urged on by Albert, that an official
proclamation announcing the transfer of power from the company to the state "should breathe feelings of generosity, benevolence and religious toleration". At
her behest, a reference threatening the "undermining of native religions and customs" was replaced by a passage guaranteeing religious freedom.
</item 8>

<item 9>
British Empire
The pro-decolonisation Labour government, elected at the 1945 general election and led by Clement Attlee, moved quickly to tackle the most pressing issue facing
the empire: that of Indian independence. India's two major political parties—the Indian National Congress and the Muslim League—had been campaigning for
independence for decades, but disagreed as to how it should be implemented. Congress favoured a unified secular Indian state, whereas the League, fearing
domination by the Hindu majority, desired a separate Islamic state for Muslim-majority regions. Increasing civil unrest and the mutiny of the Royal Indian Navy
during 1946 led Attlee to promise independence no later than 1948. When the urgency of the situation and risk of civil war became apparent, the newly appointed
(and last) Viceroy, Lord Mountbatten, hastily brought forward the date to 15 August 1947. The borders drawn by the British to broadly partition India into Hindu
and Muslim areas left tens of millions as minorities in the newly independent states of India and Pakistan. Millions of Muslims subsequently crossed from India
to Pakistan and Hindus vice versa, and violence between the two communities cost hundreds of thousands of lives.
</item 9>

<item 10>
British Raj
This system of governance was instituted on 28 June 1858, when, after the Indian Rebellion of 1857, the rule of the British East India Company was transferred
to the Crown in the person of Queen Victoria (who, in 1876, was proclaimed Empress of India). It lasted until 1947, when Britain ′ s Indian Empire was
partitioned into two sovereign dominion states: the Dominion of India (later the Republic of India) and the Dominion of Pakistan (later the Islamic Republic of
Pakistan, the eastern part of which, still later, became the People's Republic of Bangladesh). At the inception of the Raj in 1858, Lower Burma was already a
part of British India; Upper Burma was added in 1886, and the resulting union, Burma, was administered as an autonomous province until 1937, when it became a
separate British colony, gaining its own independence in 1948.
</item 10>

<item 11>
Indian Rebellion of 1857
In the Punjab, the Sikhs crucially helped the British by providing both soldiers and support. The large princely states (Hyderabad, Mysore, Travancore, and
Kashmir), as well as the smaller ones of Rajputana, did not join the rebellion, serving the British, in the words of Governor - General Lord Canning, as
``breakwaters in a storm. ''
</item 11>

<item 12>
List of governors-general of India
After the Indian Rebellion of 1857, the company rule was brought to an end, and the British India along with princely states came under the direct rule of the
Crown. The Government of India Act 1858 created the office of Secretary of State for India in 1858 to oversee the affairs of India, which was advised by a new
Council of India with 15 members (based in London). The existing Council of Four was formally renamed as the Council of Governor General of India or Executive
Council of India. The Council of India was later abolished by Government of India Act 1935.
</item 12>

<item 13>
Governor-General of India
Viceroy and Governor - General of India Standard of the Governor - General Louis Mountbatten, the last Viceroy of India & the first Governor - General during
the dominion period Style His Excellency Residence Viceroy's House Appointer East India Company (to 1858) Emperor of India (from 1858) Formation 20 October 1774
First holder Warren Hastings Final holder Chakravarthi Rajagopalachari Abolished 26 January 1950
</item 13>

<item 14>
History of India
After this victory, Nader captured and sacked Delhi, carrying away many treasures, including the Peacock Throne. The Mughal dynasty was reduced to puppet rulers
by 1757. The remnants of the Mughal dynasty were finally defeated during the Indian Rebellion of 1857, also called the 1857 War of Independence, and the remains
of the empire were formally taken over by the British while the Government of India Act 1858 let the British Crown assume direct control of India in the form of
the new British Raj.
</item 14>

<item 15>
Governor-General of India
Upon independence in August 1947, the title of Viceroy was abolished. The representative of the British Sovereign became known once again as the Governor -
General. C. Rajagopalachari became the only Indian Governor - General. However, once India acquired independence, the Governor - General's role became almost
entirely ceremonial, with power being exercised on a day - to - day basis by the Indian cabinet. After the nation became a republic in 1950, the President of
India continued to perform the same functions.
</item 15>

<item 16>
Indian Rebellion of 1857
Almost from the moment the first sepoys mutinied in Meerut, the nature and the scope of the Indian Rebellion of 1857 has been contested and argued over.
Speaking in the House of Commons in July 1857, Benjamin Disraeli labelled it a 'national revolt' while Lord Palmerston, the Prime Minister, tried to downplay
the scope and the significance of the event as a 'mere military mutiny'. Reflecting this debate, an early historian of the rebellion, Charles Ball, used the
word mutiny in his title, but labelled it a 'struggle for liberty and independence as a people' in the text. Historians remain divided on whether the rebellion
can properly be considered a war of Indian independence or not, although it is popularly considered to be one in India. Arguments against include:
</item 16>

<item 17>
Nawabs of Bengal and Murshidabad
The break - up of the centralised Mughal empire by 1750, led to the creation of numerous semi-independent kingdoms (all provinces of the former Mughal empire).
Nawab Siraj ud - Daulah was defeated by the British forces of Sir Robert Clive in the Battle of Plassey in 1757. Thereafter the Nawab of Bengal became a
``puppet ruler ''depending on military support from British East India company to secure their throne. Siraj - ud - Daulah was replaced by Mir Jaffer. He was
personally led to the throne by Robert Clive, after triumph of the British in the battle. He briefly tried to re-assert his power by allying with the Dutch, but
this plan was ended by the Battle of Chinsurah.
</item 17>

<item 18>
Nawabs of Bengal and Murshidabad
After the defeat at Battle of Buxar and grant of the Diwani (revenue collection) of Bengal by the then Mughal Emperor Shah Alam II, to the British East India
Company in August 1765 and the appointment of Warren Hastings by the East India Company as their first Governor General of Bengal in 1773, the Nawabs authority
became restricted. By 1773, British East India company asserted much authority and formed the Bengal Presidency over areas ruled by the Nawabs i.e. the Bengal
subah, along with some other regions and abolished the system of Dual Government. In 1793 (during Nawab Mubarak ud - Daulah's reign), the Nizamat (military
power, civil and criminal justice) was abolished, British East India company thus annexed this former Mughal province as part of their empire and took complete
control of the region, and the Nawabs of Bengal became mere pensioners of the British East India Company. All the Diwan offices except the Diwan Ton were also
abolished.
</item 18>

<item 19>
Indian Rebellion of 1857
After the outbreak of the mutiny in Meerut, the rebels very quickly reached Delhi, whose 81 - year - old Mughal ruler, Bahadur Shah Zafar, they declared the
Emperor of Hindustan. Soon, the rebels had also captured large tracts of the North - Western Provinces and Awadh (Oudh). The East India Company's response came
rapidly as well. With help from reinforcements, Kanpur was retaken by mid-July 1857, and Delhi by the end of September. However, it then took the remainder of
1857 and the better part of 1858 for the rebellion to be suppressed in Jhansi, Lucknow, and especially the Awadh countryside. Other regions of Company
controlled India -- Bengal province, the Bombay Presidency, and the Madras Presidency -- remained largely calm. In the Punjab, the Sikh princes crucially helped
the British by providing both soldiers and support.
</item 19>

<item 20>
British Raj
The British Raj (/ rɑːdʒ /; from rāj, literally, ``rule ''in Hindustani) was the rule by the British Crown in the Indian subcontinent between 1858 and 1947. The
rule is also called Crown rule in India, or direct rule in India. The region under British control was commonly called British India or simply India in
contemporaneous usage, and included areas directly administered by the United Kingdom, which were collectively called British India, and those ruled by
indigenous rulers, but under British tutelage or paramountcy, and called the princely states. The de facto political amalgamation was also called the Indian
Empire and after 1876 issued passports under that name. As India, it was a founding member of the League of Nations, a participating nation in the Summer
Olympics in 1900, 1920, 1928, 1932, and 1936, and a founding member of the United Nations in San Francisco in 1945.
</item 20>
=== END ITEM id=ff54e4ca8d5d4315 ===

=== ITEM id=d8781522e1c1d81d ===
Gold sentences and facts:
Sentence 0: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 0.0: There had been significant earlier attempts to reform the Catholic Church before Luther, such as those of Jan Hus, Peter Waldo, and John Wycliffe.
  Fact 0.1: Martin Luther is widely acknowledged to have started the Reformation with the Ninety-five Theses.
  Fact 0.2: Luther began by criticising the sale of indulgences.
  Fact 0.3: Luther insisted that the Pope had no authority over purgatory.
  Fact 0.4: Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 0.5: The Protestant Reformation incorporated a complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 0.6: The Protestant Reformation incorporated the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 0.7: The core motivation behind the Reformation's changes was theological.
  Fact 0.8: Other factors in the Reformation included the rise of nationalism.
  Fact 0.9: Other factors in the Reformation included the Western Schism, which eroded loyalty to the Papacy.
  Fact 0.10: Other factors in the Reformation included the perceived corruption of the Roman Curia.
  Fact 0.11: Other factors in the Reformation included the impact of humanism.
  Fact 0.12: Other factors in the Reformation included the new learning of the Renaissance, which questioned much traditional thought.
Sentence 1: Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
  Fact 1.0: Wittenberg is a district in the east of Saxony-Anhalt, Germany.
  Fact 1.1: Anhalt-Bitterfeld is a neighboring district of Wittenberg, lying to the west.
  Fact 1.2: The district-free city of Dessau-Roßlau is a neighboring area of Wittenberg.
  Fact 1.3: The districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg neighbor Wittenberg.
  Fact 1.4: The district of Nordsachsen in the Free State of Saxony neighbors Wittenberg.
Sentence 2: Brian Michael Noble (born 11 April 1936) is an English prelate who served in the Roman Catholic Church as the Bishop of Shrewsbury from 1995 to 2010.
  Fact 2.0: Brian Michael Noble was born on 11 April 1936.
  Fact 2.1: Brian Michael Noble is an English prelate.
  Fact 2.2: Brian Michael Noble served in the Roman Catholic Church as the Bishop of Shrewsbury.
  Fact 2.3: Brian Michael Noble was Bishop of Shrewsbury from 1995 to 2010.
Sentence 3: Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
  Fact 3.0: Martin Luther had harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints.
  Fact 3.1: Theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church.
  Fact 3.2: Luther held fast to the belief that Mary was a perpetual virgin.
  Fact 3.3: Luther held fast to the belief that Mary was the Theotokos or Mother of God.
  Fact 3.4: Special attention is given to the assertion that Luther, some three hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view.
  Fact 3.5: Others maintain that Luther in later years changed his position on the Immaculate Conception.
  Fact 3.6: The Immaculate Conception was undefined in the Church at the time Luther changed his position.
  Fact 3.7: Luther maintained the sinlessness of Mary throughout her life.
  Fact 3.8: Early in his life, Luther held that the Assumption of Mary was an understood fact.
  Fact 3.9: Luther later stated that the Bible did not say anything about the Assumption of Mary.
  Fact 3.10: Luther stopped celebrating the feast of the Assumption of Mary.
  Fact 3.11: Important to Luther was the belief that Mary and the saints do live on after death.
  Fact 3.12: Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary.
  Fact 3.13: Luther's treatment of Mary's veneration ranged from childlike piety to sophisticated polemics.
  Fact 3.14: Luther's views on Mary were intimately linked to his Christocentric theology.
  Fact 3.15: Luther's views on Mary had consequences for liturgy and piety.
  Fact 3.16: Luther, while revering Mary, came to criticize the 'Papists' for blurring the line between high admiration of the grace of God in a human being and religious service given to another creature.
  Fact 3.17: Luther considered the Roman Catholic practice of celebrating saints' days to be idolatry.
  Fact 3.18: Luther considered the Roman Catholic practice of making intercessory requests addressed especially to Mary and other departed saints to be idolatry.
  Fact 3.19: Luther's final thoughts on Marian devotion and veneration are preserved in a sermon.
  Fact 3.20: The sermon was preached at Wittenberg only a month before Luther's death.

Retrieved items:
<item 1>
Wittenberg (district)
Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of
Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
</item 1>

<item 2>
Mary, mother of Jesus
Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught,
and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his
Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between
high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic
practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts
on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
</item 2>

<item 3>
Isenburg-Arnfels
Isenburg-Arnfels was the name of a state of the Holy Roman Empire, located in the Bad Hönningen area in modern Rhineland-Palatinate, Germany.
</item 3>

<item 4>
Landesmuseum Württemberg
The museum's main location is the Old Castle in Stuttgart. The nearby granary and the cellar of the New Castle also contain parts of the collections as well as
Waldenbuch Castle outside of Stuttgart.
</item 4>

<item 5>
Florstadt
Florstadt is a town in the Wetteraukreis, in Hesse, Germany. It is located approximately 26 kilometers (16 miles) northeast of Frankfurt am Main. It received
town privileges in 2007.
</item 5>

<item 6>
Isenburg-Wied
Isenburg-Wied was the name of a state of the Holy Roman Empire, based around Neuwied in modern Rhineland-Palatinate, Germany. It was renamed from
Isenburg-Braunsberg in 1388, and was superseded by Wied in 1462.
</item 6>

<item 7>
Werra Viaduct, Hedemünden
The Werra viaducts near Hedemünden, Germany are two bridges crossing the valley of the river Werra. They are located in southern Lower Saxony and provide
crossings for the A 7 motorway and the Hanover-Würzburg high-speed rail line. The bridges are located 33 metres apart from each other.
</item 7>

<item 8>
Wölfersheim
Wölfersheim is a municipality in the Wetteraukreis in Hessen, Germany. It is located approximately 34 kilometers north of Frankfurt am Main.
</item 8>

<item 9>
Kassel
Kassel (; spelled Cassel until 1928) is a city located on the Fulda River in northern Hesse, Germany. It is the administrative seat of the Regierungsbezirk
Kassel and the district of the same name and had 200,507 inhabitants in December 2015. The former capital of the state of Hesse-Kassel has many palaces and
parks, including the Bergpark Wilhelmshöhe, which is a UNESCO World Heritage Site. Kassel is also known for the "documenta" exhibitions of contemporary art.
Kassel has a public university with 25,000 students (2018) and a multicultural population (39% of the citizens in 2017 had a migration background).
</item 9>

<item 10>
Brian Noble (bishop)
Brian Michael Noble (born 11 April 1936) is an English prelate who served in the Roman Catholic Church as the Bishop of Shrewsbury from 1995 to 2010.
</item 10>
=== END ITEM id=d8781522e1c1d81d ===

=== ITEM id=8312e83aa28f9436 ===
Gold sentences and facts:
Sentence 0: A Distinguished Member of the Humane Society is an 1831 oil on canvas work by English painter Sir Edwin Henry Landseer depicting a Newfoundland dog. The original was damaged in a flood whilst on loan to the Tate Gallery in 1928, and was returned to public view for the first time in 50 years after it was restored in 2009.
  Fact 0.0: A Distinguished Member of the Humane Society is an 1831 oil on canvas work.
  Fact 0.1: A Distinguished Member of the Humane Society was painted by English painter Sir Edwin Henry Landseer.
  Fact 0.2: A Distinguished Member of the Humane Society depicts a Newfoundland dog.
  Fact 0.3: The original A Distinguished Member of the Humane Society was damaged in a flood whilst on loan to the Tate Gallery in 1928.
  Fact 0.4: The original was returned to public view for the first time in 50 years after it was restored in 2009.
Sentence 1: Sir Edwin Landseer Lutyens, (; ; 29 March 1869 – 1 January 1944) was an English architect known for imaginatively adapting traditional architectural styles to the requirements of his era. He designed many English country houses, war memorials and public buildings. In his biography, the writer Christopher Hussey wrote, "In his lifetime (Lutyens) was widely held to be our greatest architect since Wren if not, as many maintained, his superior". The architectural historian Gavin Stamp described him as "surely the greatest British architect of the twentieth (or of any other) century".
  Fact 1.0: Sir Edwin Landseer Lutyens was an English architect.
  Fact 1.1: Sir Edwin Landseer Lutyens was born on 29 March 1869 and died on 1 January 1944.
  Fact 1.2: Sir Edwin Landseer Lutyens was known for imaginatively adapting traditional architectural styles to the requirements of his era.
  Fact 1.3: Sir Edwin Landseer Lutyens designed many English country houses, war memorials and public buildings.
  Fact 1.4: The writer Christopher Hussey wrote that in his lifetime Lutyens was widely held to be our greatest architect since Wren if not, as many maintained, his superior.
  Fact 1.5: The architectural historian Gavin Stamp described Lutyens as 'surely the greatest British architect of the twentieth (or of any other) century'.

Retrieved items:
<item 1>
Neil Patrick Harris
Neil Patrick Harris (born June 15, 1973) is an American actor, comedian, magician, and singer, known primarily for his comedy roles on television and his
dramatic and musical stage roles. On television, he is known for playing the title character on Doogie Howser, M.D. (1989 -- 1993), Barney Stinson on How I Met
Your Mother (2005 -- 2014, for which he was nominated for four Emmy Awards), and Count Olaf on A Series of Unfortunate Events (2017 onward).
</item 1>

<item 2>
The Vet's Daughter
"The Vet's Daughter" is the fictional tale of Alice Rowlands, the daughter of a South London veterinarian in the Edwardian era. Alice's father is a bully who
rules their repressed house through terror. Alice's frail mother dies and is swiftly replaced in the family home by her father's brash and sexually savvy new
girlfriend. The confusion and abuse heaped on Alice combined with her ultimate optimism lead to her discovering her own occult powers, with disastrous results.
The quality of the writing and of that "innocent eye which observes with childlike simplicity the most fantastic or the most ominous occurrence" was praised by
Graham Greene.
</item 2>

<item 3>
Dog with a Blog
Stan panicked and shouted Robert's name right in front of her, exposing his secret and making Grandma James faint. Stan is also very sensitive about being
called ``just a dog '', which Avery called him in the episode`` Stan Runs Away''. After a year of secretly writing a blog about his experiences with the family,
Avery, Chloe, and Tyler soon discover Stan's blog in ``The Kids Find Out Stan Blogs ''.
</item 3>

<item 4>
William Luxton
Luxton was a founder of the Winnipeg Humane Society. He served as chairman of the Winnipeg School Board from 1885-87.
</item 4>

<item 5>
Chow Hound
Chow Hound is a Looney Tunes (reissued as a Blue Ribbon Merrie Melodies in 1959) animated short directed by Chuck Jones and written by Michael Maltese. Released
June 16, 1951, the voices are performed by Mel Blanc, Bea Benaderet and John T. Smith.
</item 5>

<item 6>
Alfred E. Neuman
Alfred E. Neuman is the fictitious mascot and cover boy of the American humor magazine Mad. The character's face had drifted through U.S. iconography for
decades before being claimed by Mad editor Harvey Kurtzman in 1954 and later named by the magazine's second editor Al Feldstein in 1956. Since his debut in Mad,
Neuman's likeness has appeared on the cover of all but a handful of the magazine's 550 + issues, distinguished by jug ears, a missing front tooth, and one eye
lower than the other. His face is rarely seen in profile; he has virtually always been shown in front view, directly from behind, or in silhouette.
</item 6>

<item 7>
Christopher Robin Milne
Christopher Robin Milne (21 August 1920 – 20 April 1996) was an English bookseller and the only son of author A. A. Milne. As a child, he was the basis of the
character Christopher Robin in his father's Winnie-the-Pooh stories and in two books of poems.
</item 7>

<item 8>
Humanism
This early group was democratically organised, with male and female members participating in the election of the leadership and promoted knowledge of the
sciences, philosophy, and the arts. The Ethical Culture movement was founded in 1876. The movement's founder, Felix Adler, a former member of the Free Religious
Association, conceived of Ethical Culture as a new religion that would retain the ethical message at the heart of all religions. Ethical Culture was religious
in the sense of playing a defining role in people's lives and addressing issues of ultimate concern.
</item 8>

<item 9>
Dog with a Blog
The Voice of ``Stan ''(Stephen Full) is the James - Jennings family's new dog who blogs and talks. He keeps his secret of talking from Ellen and Bennett, and
the only people who know that Stan can talk are Avery, Tyler, Chloe, Karl, and Grandma James. Stan hates noisy pomeranians and has a deep love of poodles. It is
shown that Avery is his favorite child which is also based on the fact they talk to each other the most of the three kids. As shown in`` World of Woofcraft'',
he likes the game ``Realm of the Tower ''. Although at times he seems almost human, he is still a dog and has many dog qualities and is very sensitive about it.
Stan, while he does not like to admit it, is also part cat and blames the fact that his dog ancestor`` married'' his one cat ancestor because it was the 1970s.
Stan has a beloved toy monkey named Robert who is his companion. Grandma James found Robert while cleaning the family room and announced that the toy was so
disgustingly filthy, it was going straight to the trash.
</item 9>

<item 10>
A Distinguished Member of the Humane Society
A Distinguished Member of the Humane Society is an 1831 oil on canvas work by English painter Sir Edwin Henry Landseer depicting a Newfoundland dog. The
original was damaged in a flood whilst on loan to the Tate Gallery in 1928, and was returned to public view for the first time in 50 years after it was restored
in 2009.
</item 10>
=== END ITEM id=8312e83aa28f9436 ===

=== ITEM id=b631db089317874e ===
Gold sentences and facts:
Sentence 0: The area of modern - day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd and parts of Eastern Arabia (Al - Ahsa) and Southern Arabia ('Asir). The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud. He united the four regions into a single state through a series of conquests beginning in 1902 with the capture of Riyadh, the ancestral home of his family, the House of Saud. Saudi Arabia has since been an absolute monarchy, effectively a hereditary dictatorship governed along Islamic lines. The ultraconservative Wahhabi religious movement within Sunni Islam has been called ``the predominant feature of Saudi culture '', with its global spread largely financed by the oil and gas trade. Saudi Arabia is sometimes called`` the Land of the Two Holy Mosques'' in reference to Al - Masjid al - Haram (in Mecca) and Al - Masjid an - Nabawi (in Medina), the two holiest places in Islam. As of 2013, the state had a total population of 28.7 million, of which 20 million were Saudi nationals and 8 million were foreigners. As of 2017, the population is 33 million. The state's official language is Arabic.
  Fact 0.0: The area of modern-day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd, parts of Eastern Arabia (Al-Ahsa), and Southern Arabia ('Asir).
  Fact 0.1: The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud.
  Fact 0.2: Ibn Saud united the four regions into a single state.
  Fact 0.3: Ibn Saud united the four regions through a series of conquests beginning in 1902 with the capture of Riyadh.
  Fact 0.4: Riyadh was the ancestral home of Ibn Saud's family, the House of Saud.
  Fact 0.5: Saudi Arabia has since been an absolute monarchy.
  Fact 0.6: Saudi Arabia is effectively a hereditary dictatorship governed along Islamic lines.
  Fact 0.7: The ultraconservative Wahhabi religious movement within Sunni Islam has been called 'the predominant feature of Saudi culture'.
  Fact 0.8: The global spread of Wahhabism has been largely financed by the oil and gas trade.
  Fact 0.9: Saudi Arabia is sometimes called 'the Land of the Two Holy Mosques'.
  Fact 0.10: The Land of the Two Holy Mosques refers to Al-Masjid al-Haram (in Mecca) and Al-Masjid an-Nabawi (in Medina).
  Fact 0.11: Mecca and Medina are the two holiest places in Islam.
  Fact 0.12: As of 2013, Saudi Arabia had a total population of 28.7 million.
  Fact 0.13: As of 2013, 20 million of Saudi Arabia's population were Saudi nationals.
  Fact 0.14: As of 2013, 8 million of Saudi Arabia's population were foreigners.
  Fact 0.15: As of 2017, Saudi Arabia's population is 33 million.
  Fact 0.16: The state's official language is Arabic.
Sentence 1: Shiraz is the economic center of southern Iran. The second half of the 19th century witnessed certain economic developments that greatly changed the economy of Shiraz. The opening of the Suez Canal in 1869 allowed the extensive import into southern Iran of inexpensive European factory-made goods, either directly from Europe or via India. Farmers in unprecedented numbers began planting cash crops such as opium poppy, tobacco, and cotton. Many of these export crops passed through Shiraz on their way to the Persian Gulf. Iranian long-distance merchants from Fars developed marketing networks for these commodities, establishing trading houses in Bombay, Calcutta, Port Said, Istanbul and even Hong Kong.Shiraz's economic base is in its provincial products, which include grapes, citrus fruits, cotton and rice. Industries such as cement production, sugar, fertilizers, textile products, wood products, metalwork and rugs dominate. Shirāz also has a major oil refinery and is also a major center for Iran's electronic industries. 53% of Iran's electronic investment has been centered in Shiraz.
  Fact 1.0: Shiraz is the economic center of southern Iran.
  Fact 1.1: The second half of the 19th century witnessed economic developments that greatly changed the economy of Shiraz.
  Fact 1.2: The opening of the Suez Canal in 1869 allowed extensive import into southern Iran of inexpensive European factory-made goods.
  Fact 1.3: These European goods were imported either directly from Europe or via India.
  Fact 1.4: Farmers in unprecedented numbers began planting cash crops such as opium poppy, tobacco, and cotton.
  Fact 1.5: Many of these export crops passed through Shiraz on their way to the Persian Gulf.
  Fact 1.6: Iranian long-distance merchants from Fars developed marketing networks for these commodities.
  Fact 1.7: These merchants established trading houses in Bombay, Calcutta, Port Said, Istanbul and even Hong Kong.
  Fact 1.8: Shiraz's economic base is in its provincial products, which include grapes, citrus fruits, cotton and rice.
  Fact 1.9: Industries in Shiraz such as cement production, sugar, fertilizers, textile products, wood products, metalwork and rugs dominate.
  Fact 1.10: Shiraz has a major oil refinery.
  Fact 1.11: Shiraz is a major center for Iran's electronic industries.
  Fact 1.12: 53% of Iran's electronic investment has been centered in Shiraz.
Sentence 2: Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل ‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally. The population of Israel was estimated in 2017 to be 8,777,580 people, of whom 74.7% were Jewish, 20.8% Arab and 4.5% others.
  Fact 2.0: Israel is a country in the Middle East.
  Fact 2.1: Israel is officially the State of Israel.
  Fact 2.2: Israel lies on the southeastern shore of the Mediterranean Sea.
  Fact 2.3: Israel lies on the northern shore of the Red Sea.
  Fact 2.4: Israel has land borders with Lebanon to the north, Syria to the northeast, and Jordan to the east.
  Fact 2.5: Israel has land borders with the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively.
  Fact 2.6: Israel has a land border with Egypt to the southwest.
  Fact 2.7: Israel contains geographically diverse features within its relatively small area.
  Fact 2.8: Israel's economy and technology center is Tel Aviv.
  Fact 2.9: Israel's seat of government and proclaimed capital is Jerusalem.
  Fact 2.10: The state's sovereignty over East Jerusalem is not recognised internationally.
  Fact 2.11: The population of Israel was estimated in 2017 to be 8,777,580 people.
  Fact 2.12: In 2017, 74.7% of Israel's population was Jewish.
  Fact 2.13: In 2017, 20.8% of Israel's population was Arab.
  Fact 2.14: In 2017, 4.5% of Israel's population was others.
Sentence 3: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 3.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 3.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 3.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 3.3: The Kingdom of Saudi Arabia lies north of Yemen.
  Fact 3.4: Saudi Arabia's extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 3.5: The kingdom occupies 80% of the Arabian Peninsula.
  Fact 3.6: Most of Saudi Arabia's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 3.7: Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 3.8: Because of the undefined boundaries, the exact size of Saudi Arabia remains unknown.
  Fact 3.9: The Saudi government estimate of the country's size is 2,217,949 square kilometres.
  Fact 3.10: Other reputable estimates of the country's size vary between 2,149,690 and 2,240,000 square kilometres.
  Fact 3.11: Less than 1% of Saudi Arabia's total area is suitable for cultivation.
  Fact 3.12: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.

Retrieved items:
<item 1>
Palestinian territories
Palestinian territories and occupied Palestinian territories (OPT or oPt) are terms often used to describe the West Bank (including East Jerusalem) and the Gaza
Strip, which are occupied or otherwise under the control of Israel. Israeli governments have maintained that the area involved is within territorial dispute.
The extent of the territories, while subject to future negotiations, have frequently been defined by the Green Line.
</item 1>

<item 2>
Ami'oz
Ami'oz () is a moshav in southern Israel. Located in the Hevel Eshkol area of the north-western Negev desert near the border with the Gaza Strip, it falls under
the jurisdiction of Eshkol Regional Council. In it had a population of .
</item 2>

<item 3>
Hevel Eilot Regional Council
Hevel Eilot Regional Council (, "Mo'atza Azorit Hevel Eilot") is a regional council in the Southern District of Israel, near the city of Eilat. It is the
southernmost regional council in Israel.
</item 3>

<item 4>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 4>

<item 5>
Agriculture in Pennsylvania
Historically, different geographic locations in Pennsylvania were centers for different forms of agricultural production, with fruit production occurring in the
Adams County region, fruit and vegetables in the Lake Erie region, and potatoes in the Lehigh County region. Modern agricultural production in Pennsylvania
includes corn, wheat, oats, barley, sorghum, soybeans, tobacco, sunflowers, potatoes, and sweet potatoes.
</item 5>

<item 6>
Ashkenazi Jews
Historical records show evidence of Jewish communities north of the Alps and Pyrenees as early as the 8th and 9th century. By the 11th century Jewish settlers,
moving from southern European and Middle Eastern centers, appear to have begun to settle in the north, especially along the Rhine, often in response to new
economic opportunities and at the invitation of local Christian rulers. Thus Baldwin V, Count of Flanders, invited Jacob ben Yekutiel and his fellow Jews to
settle in his lands; and soon after the Norman Conquest of England, William the Conqueror likewise extended a welcome to continental Jews to take up residence
there. Bishop Rüdiger Huzmann called on the Jews of Mainz to relocate to Speyer. In all of these decisions, the idea that Jews had the know-how and capacity to
jump-start the economy, improve revenues, and enlarge trade seems to have played a prominent role. Typically Jews relocated close to the markets and churches in
town centres, where, though they came under the authority of both royal and ecclesiastical powers, they were accorded administrative autonomy.
</item 6>

<item 7>
British Empire
The British Mandate of Palestine, where an Arab majority lived alongside a Jewish minority, presented the British with a similar problem to that of India. The
matter was complicated by large numbers of Jewish refugees seeking to be admitted to Palestine following the Holocaust, while Arabs were opposed to the creation
of a Jewish state. Frustrated by the intractability of the problem, attacks by Jewish paramilitary organisations and the increasing cost of maintaining its
military presence, Britain announced in 1947 that it would withdraw in 1948 and leave the matter to the United Nations to solve. The UN General Assembly
subsequently voted for a plan to partition Palestine into a Jewish and an Arab state.
</item 7>

<item 8>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 8>

<item 9>
Route 888 (Israel)
Route 888 is a north-south regional highway in northern Israel. It begins at Beit Tzida junction with Highway 87 and ends at Beit HaMekhes junction with Highway
91.
</item 9>

<item 10>
Israel
After World War II, Britain found itself in intense conflict with the Jewish community over Jewish immigration limits, as well as continued conflict with the
Arab community over limit levels. The Haganah joined Irgun and Lehi in an armed struggle against British rule. At the same time, hundreds of thousands of Jewish
Holocaust survivors and refugees sought a new life far from their destroyed communities in Europe. The Yishuv attempted to bring these refugees to Palestine but
many were turned away or rounded up and placed in detention camps in Atlit and Cyprus by the British. Escalating violence culminated with the 1946 King David
Hotel bombing which Bruce Hoffman characterized as one of the "most lethal terrorist incidents of the twentieth century". In 1947, the British government
announced it would withdraw from Mandatory Palestine, stating it was unable to arrive at a solution acceptable to both Arabs and Jews.
</item 10>

<item 11>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 11>

<item 12>
Gazit
Gazit () is a kibbutz in northern Israel. Located in the Galilee, it falls under the jurisdiction of Jezreel Valley Regional Council. In it had a population of
.
</item 12>

<item 13>
Israel
Since the existence of the earliest Jewish diaspora, many Jews have aspired to return to "Zion" and the "Land of Israel", though the amount of effort that
should be spent towards such an aim was a matter of dispute. The hopes and yearnings of Jews living in exile are an important theme of the Jewish belief system.
After the Jews were expelled from Spain in 1492, some communities settled in Palestine. During the 16th century, Jewish communities struck roots in the Four
Holy Cities—Jerusalem, Tiberias, Hebron, and Safed—and in 1697, Rabbi Yehuda Hachasid led a group of 1,500 Jews to Jerusalem. In the second half of the 18th
century, Eastern European opponents of Hasidism, known as the Perushim, settled in Palestine.
</item 13>

<item 14>
Israel
It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of
Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It
contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the
self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally
unrecognized.[note 1]
</item 14>

<item 15>
Israel
Temperatures in Israel vary widely, especially during the winter. Coastal areas, such as those of Tel Aviv and Haifa, have a typical Mediterranean climate with
cool, rainy winters and long, hot summers. The area of Beersheba and the Northern Negev has a semi-arid climate with hot summers, cool winters and fewer rainy
days than the Mediterranean climate. The Southern Negev and the Arava areas have desert climate with very hot and dry summers, and mild winters with few days of
rain. The highest temperature in the continent of Asia (54.0 °C or 129.2 °F) was recorded in 1942 at Tirat Zvi kibbutz in the northern Jordan river valley.
</item 15>

<item 16>
Israel
The following day, the armies of four Arab countries—Egypt, Syria, Transjordan and Iraq—entered what had been British Mandatory Palestine, launching the 1948
Arab–Israeli War; Contingents from Yemen, Morocco, Saudi Arabia and Sudan joined the war. The apparent purpose of the invasion was to prevent the establishment
of the Jewish state at inception, and some Arab leaders talked about driving the Jews into the sea. According to Benny Morris, Jews felt that the invading Arab
armies aimed to slaughter the Jews. The Arab league stated that the invasion was to restore law and order and to prevent further bloodshed.
</item 16>

<item 17>
Israel
Israel is served by two international airports, Ben Gurion International Airport, the country's main hub for international air travel near Tel Aviv-Yafo, Ovda
Airport in the south, as well as several small domestic airports. Ben Gurion, Israel's largest airport, handled over 12.1 million passengers in 2010. On the
Mediterranean coast, Haifa Port is the country's oldest and largest port, while Ashdod Port is one of the few deep water ports in the world built on the open
sea. In addition to these, the smaller Port of Eilat is situated on the Red Sea, and is used mainly for trading with Far East countries.
</item 17>

<item 18>
Israel
Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل
‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon
to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and
Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel
Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally.
</item 18>

<item 19>
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 19>

<item 20>
Israel
Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎
Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The
country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea.
</item 20>
=== END ITEM id=b631db089317874e ===

=== ITEM id=baa0d229a4056265 ===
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
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 1>

<item 2>
Partition of the Ottoman Empire
On the Arabian Peninsula, the Arabs were able to establish a number of independent states. In 1916 Hussein bin Ali, Sharif of Mecca, established the Kingdom of
Hejaz, while the Emirate of Riyadh was transformed into the Sultanate of Nejd. In 1926 the Kingdom of Nejd and Hejaz was formed, which in 1932 became the
kingdom of Saudi Arabia. The Mutawakkilite Kingdom of Yemen became independent in 1918, while the Arab States of the Persian Gulf became de facto British
protectorates, with some internal autonomy.
</item 2>

<item 3>
Lake Manzala
Lake Manzala ( "baḥīrat manzala"), also Manzaleh, is a brackish lake, sometimes called a lagoon, in northeastern Egypt on the Nile Delta near Port Said and a
few miles from the ancient ruins at Tanis. It is the largest of the northern deltaic lakes of Egypt. As of 2008 it is 47 km long and 30 km wide.
</item 3>

<item 4>
Arabian Peninsula
Before the modern era, it was divided into four distinct regions: Hejaz (Tihamah), Najd (Al - Yamama), Southern Arabia (Hadhramaut) and Eastern Arabia. Hejaz
and Najd make up most of Saudi Arabia. Southern Arabia consists of Yemen and some parts of Saudi Arabia (Najran, Jizan, Asir) and Oman (Dhofar). Eastern Arabia
consists of the entire coastal strip of the Persian Gulf.
</item 4>

<item 5>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 5>

<item 6>
Arabian Sea
The Arabian Sea is a region of the northern Indian Ocean bounded on the northeast and east by the Indian Peninsula on the west by Somalia and the Arabian
Peninsula, on the north by Pakistan and Iran and on the South by the Maldives. Historically the sea has been known by other names including the Erythraean Sea
and the Persian Sea. Its total area is 3,862,000 km (1,491,000 sq mi) and its maximum depth is 4,652 metres (15,262 ft). The Gulf of Aden is in the southwest,
connecting the Arabian Sea to the Red Sea through the strait of Bab - el - Mandeb, and the Gulf of Oman is in the northwest, connecting it to the Persian Gulf.
</item 6>

<item 7>
Near East
Parallel with the growth of specialized agencies for conducting or supporting statescraft in the second half of the 20th century has been the collection of
resources for scholarship and research typically in university settings. Most universities teaching the liberal arts have library and museum collections. These
are not new; however, the erection of these into "centres" of national and international interest in the second half of the 20th century have created larger
databases not available to the scholars of the past. Many of these focus on the Ancient Near East or Near East in the sense of Ancient Near East.
</item 7>

<item 8>
Karakum Desert
The desert is crossed by the second largest irrigation canal in the world, the Karakum Canal, which brings water from the Amu Darya to southern regions of the
desert. Construction on the canal was started in 1954 and completed in 1958. It is 1,375 km in length, and carries 13-20 km³ of water annually. Leakages from
the canal have created lakes and ponds along the canal and the rise in groundwater has caused widespread soil salination.
</item 8>

<item 9>
Cotton
Since cotton is somewhat salt and drought tolerant, this makes it an attractive crop for arid and semiarid regions. As water resources get tighter around the
world, economies that rely on it face difficulties and conflict, as well as potential environmental problems. For example, improper cropping and irrigation
practices have led to desertification in areas of Uzbekistan, where cotton is a major export. In the days of the Soviet Union, the Aral Sea was tapped for
agricultural irrigation, largely of cotton, and now salination is widespread.
</item 9>

<item 10>
History of Saudi Arabia
For much of the region's history a patchwork of tribal rulers controlled most of the area. The Al Saud (the Saudi royal family) emerged as minor tribal rulers
in Najd in central Arabia. From the mid-18th century, imbued with the religious zeal of the Wahhabi Islamic movement, they became aggressively expansionist.
Over the following 150 years, the extent of the Al Saud territory fluctuated. However, between 1902 and 1927, the Al Saud leader, Abdulaziz, carried out a
series of wars of conquest which resulted in his establishing the Kingdom of Saudi Arabia in 1930.
</item 10>

<item 11>
Oxyrhynchus
For more than 1000 years, the inhabitants of Bahnasa dumped garbage at a series of sites out in the desert sands beyond the town limits. The fact that the town
was built on a canal rather than on the Nile itself was important, because this meant that the area did not flood every year with the rising of the river, as
did the districts along the riverbank. When the canals dried up, the water table fell and never rose again. The area west of the Nile has virtually no rain, so
the garbage dumps of Oxyrhynchus were gradually covered with sand and were forgotten for another 1000 years.
</item 11>

<item 12>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 12>

<item 13>
Saudi Arabia
The area of modern - day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd and parts of Eastern Arabia (Al - Ahsa) and Southern Arabia
('Asir). The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud. He united the four regions into a single state through a series of conquests beginning in
1902 with the capture of Riyadh, the ancestral home of his family, the House of Saud. Saudi Arabia has since been an absolute monarchy, effectively a hereditary
dictatorship governed along Islamic lines. The ultraconservative Wahhabi religious movement within Sunni Islam has been called ``the predominant feature of
Saudi culture '', with its global spread largely financed by the oil and gas trade. Saudi Arabia is sometimes called`` the Land of the Two Holy Mosques'' in
reference to Al - Masjid al - Haram (in Mecca) and Al - Masjid an - Nabawi (in Medina), the two holiest places in Islam. As of 2013, the state had a total
population of 28.7 million, of which 20 million were Saudi nationals and 8 million were foreigners.
</item 13>

<item 14>
Red Sea
The Red Sea (also the Erythraean Sea) is a seawater inlet of the Indian Ocean, lying between Africa and Asia. The connection to the ocean is in the south
through the Bab el Mandeb strait and the Gulf of Aden. To the north lie the Sinai Peninsula, the Gulf of Aqaba, and the Gulf of Suez (leading to the Suez
Canal). The Red Sea is a Global 200 ecoregion. The sea is underlain by the Red Sea Rift which is part of the Great Rift Valley.
</item 14>

<item 15>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 15>

<item 16>
Near East
Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the
discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
</item 16>

<item 17>
Near East
One such institution is the Centre for the Study of Ancient Documents (CSAD) founded by and located centrally at Oxford University, Great Britain. Among its
many activities CSAD numbers "a long-term project to create a library of digitised images of Greek inscriptions." These it arranges by region. The Egypt and the
Near East region besides Egypt includes Cyprus, Persia and Afghanistan but not Asia Minor (a separate region).
</item 17>

<item 18>
Water resources
Desalination is an artificial process by which saline water (generally sea water) is converted to fresh water.  The most common desalination processes are
distillation and reverse osmosis.  Desalination is currently expensive compared to most alternative sources of water, and only a very small fraction of total
human use is satisfied by desalination. It is usually only economically practical for high-valued uses (such as household and industrial uses) in arid areas.
However, there is growth in desalination for agricultural use, and highly populated areas such as Singapore or California. The most extensive use is in the
Persian Gulf.
</item 18>

<item 19>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 19>

<item 20>
Geography of Saudi Arabia
The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen.
Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The
kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly
two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size
of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and
2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the
towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
</item 20>
=== END ITEM id=baa0d229a4056265 ===

=== ITEM id=7662c8c4487f401b ===
Gold sentences and facts:
Sentence 0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 0.0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia.
  Fact 0.1: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 0.2: Myanmar lies along the Indian and Eurasian Plates, to the southeast of the Himalayas.
  Fact 0.3: To Myanmar's west is the Bay of Bengal.
  Fact 0.4: To Myanmar's south is the Andaman Sea.
  Fact 0.5: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 1: That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos. Many Laotians believe it is inhabited by a seven-headed nāga who tried to protect them from an invasion by the Siamese army in 1827.
  Fact 1.0: That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos.
  Fact 1.1: Many Laotians believe That Dam is inhabited by a seven-headed nāga.
  Fact 1.2: The seven-headed nāga tried to protect Laotians from an invasion by the Siamese army in 1827.
Sentence 2: For most of its independent years, the country has been engrossed in rampant ethnic strife and Burma's myriad ethnic groups have been involved in one of the world's longest-running ongoing civil wars. During this time, the United Nations and several other organisations have reported consistent and systematic human rights violations in the country. In 2011, the military junta was officially dissolved following a 2010 general election, and a nominally civilian government was installed. While former military leaders still wield enormous power in the country, Burmese Military have taken steps toward relinquishing control of the government. This, along with the release of Aung San Suu Kyi and political prisoners, has improved the country's human rights record and foreign relations, and has led to the easing of trade and other economic sanctions. There is, however, continuing criticism of the government's treatment of the Muslim Rohingya minority and its poor response to the religious clashes. In the landmark 2015 election, Aung San Suu Kyi's party won a majority in both houses, ending military rule.
  Fact 2.0: For most of its independent years, Myanmar has been engrossed in rampant ethnic strife.
  Fact 2.1: Burma's myriad ethnic groups have been involved in one of the world's longest-running ongoing civil wars.
  Fact 2.2: During this time, the United Nations and several other organisations have reported consistent and systematic human rights violations in Myanmar.
  Fact 2.3: In 2011, the military junta was officially dissolved following a 2010 general election.
  Fact 2.4: In 2011, a nominally civilian government was installed in Myanmar.
  Fact 2.5: While former military leaders still wield enormous power in Myanmar, Burmese Military have taken steps toward relinquishing control of the government.
  Fact 2.6: The release of Aung San Suu Kyi and political prisoners has improved Myanmar's human rights record and foreign relations.
  Fact 2.7: The release of Aung San Suu Kyi and political prisoners has led to the easing of trade and other economic sanctions.
  Fact 2.8: There is continuing criticism of the Myanmar government's treatment of the Muslim Rohingya minority.
  Fact 2.9: There is continuing criticism of the Myanmar government's poor response to the religious clashes.
  Fact 2.10: In the landmark 2015 election, Aung San Suu Kyi's party won a majority in both houses.
  Fact 2.11: The 2015 election ended military rule in Myanmar.
Sentence 3: Of the 47 AFC member associations, a total of 44 teams entered the competition. The final tournament hosts Thailand decided to participate in qualification despite having automatically qualified for the final tournament.
  Fact 3.0: Of the 47 AFC member associations, a total of 44 teams entered the competition.
  Fact 3.1: The final tournament hosts Thailand decided to participate in qualification.
  Fact 3.2: Thailand decided to participate in qualification despite having automatically qualified for the final tournament.

Retrieved items:
<item 1>
2018 FIFA World Cup
The 2018 FIFA World Cup will be the 21st FIFA World Cup, a quadrennial international football tournament contested by the men's national teams of the member
associations of FIFA. It is scheduled to take place in Russia from 14 June to 15 July 2018, after the country was awarded the hosting rights on 2 December 2010.
This will be the first World Cup held in Europe since 2006; all but one of the stadium venues are in European Russia, west of the Ural Mountains to keep travel
time manageable.
</item 1>

<item 2>
FIFA Women's World Cup
The FIFA Women's World Cup is an international football competition contested by the senior women's national teams of the members of Fédération Internationale
de Football Association (FIFA), the sport's global governing body. The competition has been held every four years since 1991, when the inaugural tournament,
then called the FIFA Women's World Championship, was held in China.
</item 2>

<item 3>
2015 Copa América
Originally, it was to be hosted by Brazil, as suggested by the Brazilian Football Confederation (CBF) in February 2011 due to CONMEBOL's rotation policy of
tournaments being held in alphabetical order. However, due to the organization of the 2013 FIFA Confederations Cup, 2014 FIFA World Cup and the 2016 Summer
Olympics in that country, Brazil decided against also hosting the Copa América. CONMEBOL’s president Nicolas Leoz had mentioned the possibility of the
tournament being organized in Mexico (despite this country not being a member of CONMEBOL) as part of the federation's centenary celebrations. Brazil and
Chile's Football Federations discussed the idea of swapping around the order of being hosts of the 2015 and 2019 tournaments. The swap was made official in May
2012.
</item 3>

<item 4>
2017 FIFA Confederations Cup
Russia was announced as the hosts on 2 December 2010 after the country was awarded the hosting rights of the 2018 FIFA World Cup. The matches were played in
four different stadiums across four cities: Saint Petersburg, Moscow, Kazan, and Sochi. It was the first time Russia has hosted the tournament, and the third
time the Confederations Cup has been held in the European continent. As hosts, Russia qualified automatically for the tournament; they were joined by the six
winners of the FIFA confederation championships and the 2014 FIFA World Cup champions, Germany.
</item 4>

<item 5>
1998 FIFA World Cup
The tournament was won by host country France, who beat defending champions Brazil 3 -- 0 in the final. France won their first title, becoming the seventh
nation to win a World Cup, and the sixth (after Uruguay, Italy, England, West Germany and Argentina) to win the tournament on home soil. Croatia, Jamaica, Japan
and South Africa made their first appearances in the finals.
</item 5>

<item 6>
2017 FIFA Confederations Cup
Russia was announced as the host on 2 December 2010 after the country was awarded the hosting rights of the 2018 FIFA World Cup. The matches were played in four
different stadiums across four cities: Saint Petersburg, Moscow, Kazan, and Sochi. It was the first time Russia has hosted the tournament, and the third time
the Confederations Cup has been held in the European continent. As hosts, Russia qualified automatically for the tournament; they were joined by the six winners
of the FIFA confederation championships and the 2014 FIFA World Cup champions, Germany.
</item 6>

<item 7>
2016 FIFA Club World Cup
The 2016 FIFA Club World Cup (officially known as the FIFA Club World Cup Japan 2016 presented by Alibaba YunOS Auto for sponsorship reasons) was the 13th
edition of the FIFA Club World Cup, a FIFA - organised international club football tournament between the champion clubs from each of the six continental
confederations, as well as the national league champion from the host country. The tournament was hosted by Japan. Real Madrid won their second Club World Cup,
defeating hosts Kashima Antlers in the final.
</item 7>

<item 8>
Cricket World Cup
Sri Lanka as a co-host of the 1996 Cricket World Cup was the first host to win the tournament though the final was held in Pakistan. India won in 2011 as host
and was the first team to win in a final played in their own country. Australia repeated the feat in 2015. England is the only other host to have made the
final, in 1979. Other countries which have achieved or equalled their best World Cup results while co-hosting the tournament are New Zealand as finalists in
2015; Zimbabwe who reached the Super Six in 2003; and Kenya as semi-finalists in 2003. In 1987, co-hosts India and Pakistan both reached the semi-finals, but
were eliminated by Australia and England respectively. Australia in 1992, England in 1999, South Africa in 2003, and Bangladesh in 2011 have been the host teams
that were eliminated in the first round.
</item 8>

<item 9>
2026 FIFA World Cup
The FIFA Council went back and forth between 2013 and 2017 on limitations within hosting rotation based on the continental confederations. Originally, it was
set that bids to be host would not be allowed from countries belonging to confederations that hosted the two preceding tournaments. It was temporarily changed
to only prohibit countries belonging to the confederation that hosted the previous World Cup from bidding to host the following tournament, before the rule was
changed back to its prior state of two World Cups. However, the FIFA Council did make an exception to potentially grant eligibility to member associations of
the confederation of the second - to - last host of the FIFA World Cup in the event that none of the received bids fulfill the strict technical and financial
requirements. In March 2017, FIFA president Gianni Infantino confirmed that ``Europe (UEFA) and Asia (AFC) are excluded from the bidding following the selection
of Russia and Qatar in 2018 and 2022 respectively.
</item 9>

<item 10>
2026 FIFA World Cup
''Therefore, the 2026 World Cup could be hosted by one of the remaining four confederations: CONCACAF (North America; last hosted in 1994), CAF (Africa; last
hosted in 2010), CONMEBOL (South America; last hosted in 2014), or OFC (Oceania, never hosted before), or potentially by UEFA in case no bid from those four met
the requirements.
</item 10>

<item 11>
2018 Asia Cup
Originally, the tournament was scheduled to be played in India. It was moved to the United Arab Emirates, following ongoing political tensions between India and
Pakistan.
</item 11>

<item 12>
2018 FIFA World Cup
The 2018 FIFA World Cup will be the 21st FIFA World Cup, a quadrennial international football tournament contested by the men's national teams of the member
associations of FIFA. It is scheduled to take place in Russia from 14 June to 15 July 2018, after the country was awarded the hosting rights on 2 December 2010.
This will be the first World Cup held in Europe since the 2006 tournament in Germany; all but one of the stadium venues are in European Russia, west of the Ural
Mountains, to keep travel time manageable.
</item 12>

<item 13>
FIFA World Cup
FIFA World Cup Founded 1930; 88 years ago (1930) Region International (FIFA) Number of teams 32 (finals) 211 (eligible to enter qualification) Related
competitions FIFA Confederations Cup Current champions France (2nd title) Most successful team (s) Brazil (5 titles) Television broadcasters List of
broadcasters Website fifa.com/worldcup/
</item 13>

<item 14>
Switzerland
Swiss are fans of football and the national team is nicknamed the 'Nati'. The headquarters of the sport's governing body, the International Federation of
Association Football (FIFA), is located in Zürich. Switzerland hosted the 1954 FIFA World Cup, and was the joint host, with Austria, of the Euro 2008
tournament. The Swiss Super League is the nation's professional club league. For the Brasil 2014 World Cup finals tournament, the country's German-speaking
cantons will be closely monitored by local police forces to prevent celebrations beyond one hour after matches end. Europe's highest football pitch, at 2,000
metres (6,600 ft) above sea level, is located in Switzerland and is named the Ottmar Hitzfeld Stadium.
</item 14>

<item 15>
1986 FIFA World Cup
The 1986 FIFA World Cup, the 13th FIFA World Cup, was held in Mexico from 31 May to 29 June 1986. The tournament was the second to feature a 24 - team format.
With European nations not allowed to host after the previous World Cup in Spain, Colombia had been originally chosen to host the competition by FIFA but,
largely due to economic reasons, was not able to do so and officially resigned in 1982. Mexico was selected as the new host in May 1983. This was the third FIFA
World Cup tournament in succession that was hosted by a Hispanophonic country, after Spain in 1982, and Argentina in 1978.
</item 15>

<item 16>
2018 FIFA World Cup
2018 FIFA World Cup Чемпионат мира по футболу 2018 (Chempionat mira po futbolu 2018) Tournament details Host country Russia Dates 14 June -- 15 July Teams 32
(from 5 confederations) Venue (s) 12 (in 11 host cities) ← 2014 2022 →
</item 16>

<item 17>
2018 FIFA World Cup
2018 FIFA World Cup Чемпионат мира по футболу FIFA 2018 Chempionat mira po futbolu FIFA 2018 2018 FIFA World Cup official logo Tournament details Host country
Russia Dates 14 June -- 15 July Teams 32 (from 5 confederations) Venue (s) 12 (in 11 host cities) Final positions Champions France (2nd title) Runners - up
Croatia Third place Belgium Fourth place England Tournament statistics Matches played 64 Goals scored 169 (2.64 per match) Attendance 3,031,768 (47,371 per
match) Top scorer (s) Harry Kane (6 goals) Best player (s) Luka Modrić Best young player Kylian Mbappé Best goalkeeper Thibaut Courtois Fair play award Spain ←
2014 2022 →
</item 17>

<item 18>
FIFA World Cup
The current format of the competition involves a qualification phase, which currently takes place over the preceding three years, to determine which teams
qualify for the tournament phase, which is often called the World Cup Finals. After this, 32 teams, including the automatically qualifying host nation (s),
compete in the tournament phase for the title at venues within the host nation (s) over a period of about a month.
</item 18>

<item 19>
UEFA Euro 2016 Final
The UEFA Euro 2016 Final was a football match that took place on 10 July 2016 at the Stade de France in Saint - Denis, France, to determine the winners of UEFA
Euro 2016. Portugal defeated the hosts and two - time winners France 1 -- 0 after extra time, with a goal from substitute Eder, to claim its first major
tournament title. In doing so, they became the tenth nation to win the UEFA European Championship, 12 years after losing their first final at home in 2004.
France became the second host team to lose the final, after Portugal in 2004, and suffered their first defeat at a major tournament hosted in the country since
the 1960 European Nations' Cup third - place playoff against Czechoslovakia. This was the fifth European Championship final to end in a draw after 90 minutes of
play, and the second whose winners were decided by extra time, after the inaugural final in 1960.
</item 19>

<item 20>
1994 FIFA World Cup
Brazil won the tournament after beating Italy 3 -- 2 in a penalty shootout at the Rose Bowl in Pasadena, California near Los Angeles, after the game had ended 0
-- 0 after extra time. It was the first World Cup final to be decided on penalties. The victory made Brazil the first nation to win four World Cup titles.
Greece, Nigeria and Saudi Arabia made their first appearances at the tournament, as did Russia, following the breakup of the Soviet Union. A united Germany team
took part in the tournament, as the country was reunified in 1990, a few months after West Germany's victory in the 1990 World Cup.
</item 20>
=== END ITEM id=7662c8c4487f401b ===
