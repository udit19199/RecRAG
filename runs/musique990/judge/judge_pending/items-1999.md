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

=== ITEM id=7947dcbcf12dbaef ===
Gold sentences and facts:
Sentence 0: The break - up of the centralised Mughal empire by 1750, led to the creation of numerous semi-independent kingdoms (all provinces of the former Mughal empire). Nawab Siraj ud - Daulah was defeated by the British forces of Sir Robert Clive in the Battle of Plassey in 1757. Thereafter the Nawab of Bengal became a ``puppet ruler ''depending on military support from British East India company to secure their throne. Siraj - ud - Daulah was replaced by Mir Jaffer. He was personally led to the throne by Robert Clive, after triumph of the British in the battle. He briefly tried to re-assert his power by allying with the Dutch, but this plan was ended by the Battle of Chinsurah. After the defeat at Battle of Buxar and grant of the Diwani (revenue collection) of Bengal by the then Mughal Emperor Shah Alam II, to the British East India Company in August 1765 and the appointment of Warren Hastings by the East India Company as their first Governor General of Bengal in 1773, the Nawabs authority became restricted. By 1773, British East India company asserted much authority and formed the Bengal Presidency over areas ruled by the Nawabs i.e. the Bengal subah, along with some other regions and abolished the system of Dual Government. In 1793 (during Nawab Mubarak ud - Daulah's reign), the Nizamat (military power, civil and criminal justice) was abolished, British East India company thus annexed this former Mughal province as part of their empire and took complete control of the region, and the Nawabs of Bengal became mere pensioners of the British East India Company. All the Diwan offices except the Diwan Ton were also abolished.
  Fact 0.0: The break-up of the centralised Mughal empire by 1750 led to the creation of numerous semi-independent kingdoms.
  Fact 0.1: The semi-independent kingdoms were all provinces of the former Mughal empire.
  Fact 0.2: Nawab Siraj ud-Daulah was defeated by the British forces of Sir Robert Clive in the Battle of Plassey in 1757.
  Fact 0.3: After Plassey, the Nawab of Bengal became a puppet ruler depending on military support from the British East India Company to secure their throne.
  Fact 0.4: Siraj-ud-Daulah was replaced by Mir Jaffer.
  Fact 0.5: Robert Clive personally led Mir Jaffer to the throne.
  Fact 0.6: Mir Jaffer's throne was secured after the British triumph in the battle.
  Fact 0.7: Mir Jaffer briefly tried to re-assert his power by allying with the Dutch.
  Fact 0.8: The Dutch alliance plan of Mir Jaffer was ended by the Battle of Chinsurah.
  Fact 0.9: After the defeat at the Battle of Buxar, the Mughal Emperor Shah Alam II granted the Diwani (revenue collection) of Bengal to the British East India Company in August 1765.
  Fact 0.10: The East India Company appointed Warren Hastings as its first Governor General of Bengal in 1773.
  Fact 0.11: After these events, the authority of the Nawabs became restricted.
  Fact 0.12: By 1773, the British East India Company asserted much authority.
  Fact 0.13: By 1773, the British East India Company formed the Bengal Presidency over areas ruled by the Nawabs, i.e. the Bengal subah, along with some other regions.
  Fact 0.14: By 1773, the British East India Company abolished the system of Dual Government.
  Fact 0.15: In 1793, during Nawab Mubarak ud-Daulah's reign, the Nizamat (military power, civil and criminal justice) was abolished.
  Fact 0.16: In 1793 the British East India Company annexed this former Mughal province as part of its empire.
  Fact 0.17: In 1793 the British East India Company took complete control of the region.
  Fact 0.18: After 1793, the Nawabs of Bengal became mere pensioners of the British East India Company.
  Fact 0.19: All the Diwan offices except the Diwan Ton were also abolished.
Sentence 1: After the Indian Rebellion of 1857, the British East India Company, which had ruled much of India, was dissolved, and Britain's possessions and protectorates on the Indian subcontinent were formally incorporated into the British Empire. The Queen had a relatively balanced view of the conflict, and condemned atrocities on both sides. She wrote of "her feelings of horror and regret at the result of this bloody civil war", and insisted, urged on by Albert, that an official proclamation announcing the transfer of power from the company to the state "should breathe feelings of generosity, benevolence and religious toleration". At her behest, a reference threatening the "undermining of native religions and customs" was replaced by a passage guaranteeing religious freedom.
  Fact 1.0: After the Indian Rebellion of 1857, the British East India Company, which had ruled much of India, was dissolved.
  Fact 1.1: After the Indian Rebellion of 1857, Britain's possessions and protectorates on the Indian subcontinent were formally incorporated into the British Empire.
  Fact 1.2: The Queen had a relatively balanced view of the conflict.
  Fact 1.3: The Queen condemned atrocities on both sides.
  Fact 1.4: The Queen wrote of her feelings of horror and regret at the result of this bloody civil war.
  Fact 1.5: The Queen, urged on by Albert, insisted that an official proclamation announcing the transfer of power from the company to the state should breathe feelings of generosity, benevolence and religious toleration.
  Fact 1.6: At the Queen's behest, a reference threatening the undermining of native religions and customs was replaced.
  Fact 1.7: The replacement passage guaranteed religious freedom.

Retrieved items:
<item 1>
East India Company
By 1803, at the height of its rule in India, the British East India company had a private army of about 260,000 -- twice the size of the British Army, with
Indian revenues of £13,464,561, and expenses of £14,017,473. The company eventually came to rule large areas of India with its private armies, exercising
military power and assuming administrative functions. Company rule in India effectively began in 1757 and lasted until 1858, when, following the Indian
Rebellion of 1857, the Government of India Act 1858 led to the British Crown's assuming direct control of the Indian subcontinent in the form of the new British
Raj.
</item 1>

<item 2>
Nawabs of Bengal and Murshidabad
After the defeat at Battle of Buxar and grant of the Diwani (revenue collection) of Bengal by the then Mughal Emperor Shah Alam II, to the British East India
Company in August 1765 and the appointment of Warren Hastings by the East India Company as their first Governor General of Bengal in 1773, the Nawabs authority
became restricted. By 1773, British East India company asserted much authority and formed the Bengal Presidency over areas ruled by the Nawabs i.e. the Bengal
subah, along with some other regions and abolished the system of Dual Government. In 1793 (during Nawab Mubarak ud - Daulah's reign), the Nizamat (military
power, civil and criminal justice) was abolished, British East India company thus annexed this former Mughal province as part of their empire and took complete
control of the region, and the Nawabs of Bengal became mere pensioners of the British East India Company. All the Diwan offices except the Diwan Ton were also
abolished.
</item 2>

<item 3>
East India Company
During its first century of operation, the focus of the company was trade, not the building of an empire in India. Company interests turned from trade to
territory during the 18th century as the Mughal Empire declined in power and the East India Company struggled with its French counterpart, the French East India
Company (Compagnie française des Indes orientales) during the Carnatic Wars of the 1740s and 1750s. The battles of Plassey and Buxar, in which the British
defeated the Bengali powers, left the company in control of Bengal and a major military and political power in India. In the following decades it gradually
increased the extent of the territories under its control, controlling the majority of the Indian subcontinent either directly or indirectly via local puppet
rulers under the threat of force by its Presidency armies, much of which were composed of native Indian sepoys.
</item 3>

<item 4>
East India Company
The company received a Royal Charter from Queen Elizabeth I on 31 December 1600, making it the oldest among several similarly formed European East India
Companies. Wealthy merchants and aristocrats owned the company's shares. Initially the government owned no shares and had only indirect control.
</item 4>

<item 5>
History of India
After this victory, Nader captured and sacked Delhi, carrying away many treasures, including the Peacock Throne. The Mughal dynasty was reduced to puppet rulers
by 1757. The remnants of the Mughal dynasty were finally defeated during the Indian Rebellion of 1857, also called the 1857 War of Independence, and the remains
of the empire were formally taken over by the British while the Government of India Act 1858 let the British Crown assume direct control of India in the form of
the new British Raj.
</item 5>

<item 6>
Queen Victoria
After the Indian Rebellion of 1857, the British East India Company, which had ruled much of India, was dissolved, and Britain's possessions and protectorates on
the Indian subcontinent were formally incorporated into the British Empire. The Queen had a relatively balanced view of the conflict, and condemned atrocities
on both sides. She wrote of "her feelings of horror and regret at the result of this bloody civil war", and insisted, urged on by Albert, that an official
proclamation announcing the transfer of power from the company to the state "should breathe feelings of generosity, benevolence and religious toleration". At
her behest, a reference threatening the "undermining of native religions and customs" was replaced by a passage guaranteeing religious freedom.
</item 6>

<item 7>
British Raj
This system of governance was instituted on 28 June 1858, when, after the Indian Rebellion of 1857, the rule of the British East India Company was transferred
to the Crown in the person of Queen Victoria (who, in 1876, was proclaimed Empress of India). It lasted until 1947, when Britain ′ s Indian Empire was
partitioned into two sovereign dominion states: the Dominion of India (later the Republic of India) and the Dominion of Pakistan (later the Islamic Republic of
Pakistan, the eastern part of which, still later, became the People's Republic of Bangladesh). At the inception of the Raj in 1858, Lower Burma was already a
part of British India; Upper Burma was added in 1886, and the resulting union, Burma, was administered as an autonomous province until 1937, when it became a
separate British colony, gaining its own independence in 1948.
</item 7>

<item 8>
Partition of Bengal (1905)
Due to these political protests, the two parts of Bengal were reunited on 12 December 1911. A new partition which divided the province on linguistic, rather
than religious grounds followed, with the Hindi, Oriya and Assamese areas separated to form separate administrative units: Bihar and Orissa Province was created
to the west, and Assam Province to the east. The administrative capital of British India was moved from Calcutta to New Delhi as well.
</item 8>

<item 9>
List of governors-general of India
After the Indian Rebellion of 1857, the company rule was brought to an end, and the British India along with princely states came under the direct rule of the
Crown. The Government of India Act 1858 created the office of Secretary of State for India in 1858 to oversee the affairs of India, which was advised by a new
Council of India with 15 members (based in London). The existing Council of Four was formally renamed as the Council of Governor General of India or Executive
Council of India. The Council of India was later abolished by Government of India Act 1935.
</item 9>

<item 10>
British Raj
The British Raj (/ rɑːdʒ /; from rāj, literally, ``rule ''in Hindustani) was the rule by the British Crown in the Indian subcontinent between 1858 and 1947. The
rule is also called Crown rule in India, or direct rule in India. The region under British control was commonly called British India or simply India in
contemporaneous usage, and included areas directly administered by the United Kingdom, which were collectively called British India, and those ruled by
indigenous rulers, but under British tutelage or paramountcy, and called the princely states. The de facto political amalgamation was also called the Indian
Empire and after 1876 issued passports under that name. As India, it was a founding member of the League of Nations, a participating nation in the Summer
Olympics in 1900, 1920, 1928, 1932, and 1936, and a founding member of the United Nations in San Francisco in 1945.
</item 10>
=== END ITEM id=7947dcbcf12dbaef ===

=== ITEM id=bcd759dafadd8467 ===
Gold sentences and facts:
Sentence 0: Aleksandar "Saša" Petrović (14 January 1929 – 20 August 1994) was a French-born acclaimed Serbian and Yugoslav film director who was one of the leading European directors in the 1960s and one of the major figures of the Yugoslav Black Wave. Two of his films were nominated for the Academy Award for Best Foreign Language Film: "Three" in 1966 and "I Even Met Happy Gypsies" ("Feather Gatherers") in 1967. The latter (original title "Skupljaci perja") was the first movie that presented the existence of Gypsies in society and everyday life; it was also the first full-feature film where Gypsies spoke their own language, Roma. Most roles were interpreted by real Gypsies; this was their movie. "As a child, I observed them and saw in these people faith and irrationality," said Petrović "I Even Met Happy Gypsies" won the FIPRESCI Prize and the Grand Prize of the Jury at the Cannes Film Festival; it also received a nomination for a Golden Globe. In 1967 Petrović was a member of the jury at the 17th Berlin International Film Festival.
  Fact 0.0: Aleksandar 'Saša' Petrović was born on 14 January 1929.
  Fact 0.1: Aleksandar 'Saša' Petrović died on 20 August 1994.
  Fact 0.2: Aleksandar 'Saša' Petrović was French-born.
  Fact 0.3: Aleksandar 'Saša' Petrović was an acclaimed Serbian and Yugoslav film director.
  Fact 0.4: Aleksandar 'Saša' Petrović was one of the leading European directors in the 1960s.
  Fact 0.5: Aleksandar 'Saša' Petrović was one of the major figures of the Yugoslav Black Wave.
  Fact 0.6: Two of Aleksandar 'Saša' Petrović's films were nominated for the Academy Award for Best Foreign Language Film.
  Fact 0.7: The film 'Three' was nominated for the Academy Award for Best Foreign Language Film in 1966.
  Fact 0.8: The film 'I Even Met Happy Gypsies' ('Feather Gatherers') was nominated for the Academy Award for Best Foreign Language Film in 1967.
  Fact 0.9: The original title of 'I Even Met Happy Gypsies' is 'Skupljaci perja'.
  Fact 0.10: 'I Even Met Happy Gypsies' was the first movie that presented the existence of Gypsies in society and everyday life.
  Fact 0.11: 'I Even Met Happy Gypsies' was the first full-feature film where Gypsies spoke their own language, Roma.
  Fact 0.12: Most roles in 'I Even Met Happy Gypsies' were interpreted by real Gypsies.
  Fact 0.13: 'I Even Met Happy Gypsies' was the Gypsies' own movie.
  Fact 0.14: Petrović said: 'As a child, I observed them and saw in these people faith and irrationality.'
  Fact 0.15: 'I Even Met Happy Gypsies' won the FIPRESCI Prize.
  Fact 0.16: 'I Even Met Happy Gypsies' won the Grand Prize of the Jury at the Cannes Film Festival.
  Fact 0.17: 'I Even Met Happy Gypsies' received a nomination for a Golden Globe.
  Fact 0.18: In 1967, Aleksandar 'Saša' Petrović was a member of the jury at the 17th Berlin International Film Festival.
Sentence 1: Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
  Fact 1.0: Serbian is the standardized variety of the Serbo-Croatian language mainly used by Serbs.
  Fact 1.1: Serbian is the official language of Serbia.
  Fact 1.2: Serbian is co-official in the territory of Kosovo.
  Fact 1.3: Serbian is one of the three official languages of Bosnia and Herzegovina.
  Fact 1.4: Serbian is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population.
  Fact 1.5: Serbian is a recognized minority language in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
Sentence 2: Group Portrait with a Lady () is a 1977 German-French drama film directed by Aleksandar Petrović. It was entered into the 1977 Cannes Film Festival. It is based on the novel of the same name.
  Fact 2.0: Group Portrait with a Lady is a 1977 German-French drama film.
  Fact 2.1: Group Portrait with a Lady was directed by Aleksandar Petrović.
  Fact 2.2: Group Portrait with a Lady was entered into the 1977 Cannes Film Festival.
  Fact 2.3: Group Portrait with a Lady is based on the novel of the same name.
Sentence 3: Federal Republic of Yugoslavia, formed as a joint state by only Montenegro and Serbia after the breakup of Yugoslavia, from 1992–2002 (due to UN ban allowed to compete as Independent Olympic Participants at the 1992 Summer Olympics and was not allowed to compete at 1994 Winter Olympics)Two of the successor nations (Croatia and Slovenia) began to compete as independent teams at the Olympics starting at the 1992 Winter Games and Bosnia and Herzegovina at the 1992 Summer Games and as of the 2008 Summer Olympics, all six successor nations, former socialist republics, have participated independently. Kosovo, a former autonomous province, made its Olympic debut as an independent national team at the 2016 Summer Olympics.
  Fact 3.0: The Federal Republic of Yugoslavia was formed as a joint state by only Montenegro and Serbia after the breakup of Yugoslavia, from 1992–2002.
  Fact 3.1: Due to a UN ban, the Federal Republic of Yugoslavia was allowed to compete as Independent Olympic Participants at the 1992 Summer Olympics.
  Fact 3.2: The Federal Republic of Yugoslavia was not allowed to compete at the 1994 Winter Olympics.
  Fact 3.3: Croatia and Slovenia began to compete as independent teams at the Olympics starting at the 1992 Winter Games.
  Fact 3.4: Bosnia and Herzegovina began to compete as an independent team at the 1992 Summer Games.
  Fact 3.5: As of the 2008 Summer Olympics, all six successor nations, former socialist republics, have participated independently.
  Fact 3.6: Kosovo, a former autonomous province, made its Olympic debut as an independent national team at the 2016 Summer Olympics.

Retrieved items:
<item 1>
Aleksandar Petrović (film director)
In 1967 Petrović was a member of the jury at the 17th Berlin International Film Festival.
</item 1>

<item 2>
Albania at the Olympics
Albania first participated at the Summer Olympic Games in 1972. They missed the next four games, two of them due to the 1980 and 1984 boycotts, but returned for
the 1992 games in Barcelona. They have appeared in all games since then. They made their Winter Olympic Games debut in 2006. Albania normally competes in events
that include swimming, athletics, weightlifting, shooting and wrestling. The country has not yet won an Olympic medal, and along with Bosnia and Herzegovina, it
is the only European non-microstate without an Olympic medal. They have been represented by the Albanian National Olympic Committee since 1972.
</item 2>

<item 3>
Serbian language
Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language
of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority
language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and
the Czech Republic.
</item 3>

<item 4>
Group Portrait with a Lady
Group Portrait with a Lady () is a 1977 German-French drama film directed by Aleksandar Petrović. It was entered into the 1977 Cannes Film Festival. It is based
on the novel of the same name.
</item 4>

<item 5>
Somalia at the 2008 Summer Olympics
Somalia sent a delegation to compete at the 2008 Summer Olympics in Beijing, China. The country's participation at Beijing marked its seventh in the Summer
Olympics since its debut in 1972 Games. The delegation included two track and field athletes: sprinter Samiya Yuusf Omar and long-distance runner Abdinasir Said
Ibrahim. Neither athlete progressed past the first round of their respective competitions. Omar's story, having trained in Mogadishu during the Somali Civil
War, was covered by the media at the time, and later featured in a graphic novel following her death.
</item 5>

<item 6>
Yugoslavia at the Olympics
Federal Republic of Yugoslavia, formed as a joint state by only Montenegro and Serbia after the breakup of Yugoslavia, from 1992–2002 (due to UN ban allowed to
compete as Independent Olympic Participants at the 1992 Summer Olympics and was not allowed to compete at 1994 Winter Olympics)Two of the successor nations
(Croatia and Slovenia) began to compete as independent teams at the Olympics starting at the 1992 Winter Games and Bosnia and Herzegovina at the 1992 Summer
Games and as of the 2008 Summer Olympics, all six successor nations, former socialist republics, have participated independently. Kosovo, a former autonomous
province, made its Olympic debut as an independent national team at the 2016 Summer Olympics.
</item 6>

<item 7>
Olympic Games ceremony
Each country's delegation is led by a sign with the name of their country and by their nation's flag. Traditionally, Greece always enters first and leads the
parade because of its historical status as the progenitor of the Olympics, and the host nation enters last. All other participating teams enter after Greece and
before the host nation, in order according to a language selected by the organizing committee for those games, which is usually the dominant language in the
area of the host city. Announcers announce each country's name in English, French and the dominant language of the area of the host city, if neither English nor
French is the dominant language.
</item 7>

<item 8>
Kazakhstan at the Olympics
Kazakhstan first participated at the Olympic Games as an independent nation in 1994, and has sent athletes to compete in every Games since then. Prior to the
dissolution of the Soviet Union, Kazakh athletes competed as part of the Soviet Union at the Olympics, and were also part of the Unified Team in 1992.
</item 8>

<item 9>
Estonia
Sport plays an important role in Estonian culture. After declaring independence from Russia in 1918, Estonia first competed as a nation at the 1920 Summer
Olympics, although the National Olympic Committee was established in 1923. Estonian athletes took part of the Olympic Games until the country was annexed by the
Soviet Union in 1940. The 1980 Summer Olympics Sailing regatta was held in the capital city Tallinn. After regaining independence in 1991, Estonia has
participated in all Olympics. Estonia has won most of its medals in athletics, weightlifting, wrestling and cross-country skiing. Estonia has had very good
success at the Olympic games given the country's small population. Estonia's best results were being ranked 13th in the medal table at the 1936 Summer Olympics,
and 12th at the 2006 Winter Olympics.
</item 9>

<item 10>
Aleksandar Petrović (film director)
Aleksandar "Saša" Petrović (14 January 1929 – 20 August 1994) was a French-born acclaimed Serbian and Yugoslav film director who was one of the leading European
directors in the 1960s and one of the major figures of the Yugoslav Black Wave. Two of his films were nominated for the Academy Award for Best Foreign Language
Film: "Three" in 1966 and "I Even Met Happy Gypsies" ("Feather Gatherers") in 1967. The latter (original title "Skupljaci perja") was the first movie that
presented the existence of Gypsies in society and everyday life; it was also the first full-feature film where Gypsies spoke their own language, Roma. Most
roles were interpreted by real Gypsies; this was their movie. "As a child, I observed them and saw in these people faith and irrationality," said Petrović "I
Even Met Happy Gypsies" won the FIPRESCI Prize and the Grand Prize of the Jury at the Cannes Film Festival; it also received a nomination for a Golden Globe.
</item 10>
=== END ITEM id=bcd759dafadd8467 ===
