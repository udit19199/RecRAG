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

=== ITEM id=06ffeefdf3fe8c3b ===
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
Myanmar
The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper
Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well
into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly
reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s
onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the
Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
</item 1>

<item 2>
Gandhi–Irwin Pact
The Gandhi Irwin Pact was a political agreement signed by Mahatma Gandhi and the then Viceroy of India, Lord Irwin on 5 March 1931 before the second Round Table
Conference in London. Before this, the viceroy Lord Irwin announced in October 1929, a vague offer of 'dominion status' for India in an unspecified future and a
Round Table Conference to discuss a future constitution. The second round table conference which was held in 1931.
</item 2>

<item 3>
Vernacular Press Act
In British India, the Vernacular Press Act (Act of 1878) was enacted to curtail the freedom of the Indian press and prevent the expression of criticism toward
British policies -- notably, the opposition that had grown with the outset of the Second Anglo - Afghan War (1878 -- 80). The act was proposed by Lord Lytton,
then Viceroy of India, and was unanimously passed by the Viceroy's Council on March 14, 1878. The act excluded English - language publications as it was meant
to control seditious writing in 'publications in Oriental languages' everywhere in the country, except for the South. But the British totally discriminated the
Indian Press.
</item 3>

<item 4>
British Empire
Burma, which had been administered as part of the British Raj, and Sri Lanka gained their independence the following year in 1948. India, Pakistan and Sri Lanka
became members of the Commonwealth, while Burma chose not to join.
</item 4>

<item 5>
List of governors-general of India
After the Indian Rebellion of 1857, the company rule was brought to an end, and the British India along with princely states came under the direct rule of the
Crown. The Government of India Act 1858 created the office of Secretary of State for India in 1858 to oversee the affairs of India, which was advised by a new
Council of India with 15 members (based in London). The existing Council of Four was formally renamed as the Council of Governor General of India or Executive
Council of India. The Council of India was later abolished by Government of India Act 1935.
</item 5>

<item 6>
Lordship of Frisia
When the Batavian Republic was created in 1795, the Lordship of Frisia was abolished as a relic of the Ancien Régime.
</item 6>

<item 7>
First Anglo-Burmese War
The First Anglo-Burmese War, also known as the First Burma War, (Burmese: ပထမ အင်္ဂလိပ် မြန်မာ စစ်; [pətʰəma̰ ɪ́ɴɡəleiʔ mjəmà sɪʔ]; 5 March 1824 – 24 February
1826) was the first of three wars fought between the British and Burmese empires in the 19th century. The war, which began primarily over the control of
Northeastern India, ended in a decisive British victory, giving the British total control of Assam, Manipur, Cachar and Jaintia as well as Arakan Province and
Tenasserim. The Burmese were also forced to pay an indemnity of one million pounds sterling, and sign a commercial treaty.This war was the longest and most
expensive war in British Indian history.
</item 7>

<item 8>
Governor-General of India
Viceroy and Governor - General of India Standard of the Governor - General Louis Mountbatten, the last Viceroy of India & the first governor - general during
the dominion period Style His Excellency Residence Viceroy's House Appointer East India Company (to 1858) Monarch of India (from 1858) Formation 20 October 1774
First holder Warren Hastings Final holder Chakravarthi Rajagopalachari Abolished 26 January 1950
</item 8>

<item 9>
Slavery Abolition Act 1833
The Slavery Abolition Act 1833 (3 & 4 Will. IV c. 73) was an 1833 Act of the Parliament of the United Kingdom abolishing slavery throughout the British Empire
(with the exceptions ``of the Territories in the Possession of the East India Company '', Ceylon, now Sri Lanka, and Saint Helena; the exceptions were
eliminated in 1843). The Act was repealed in 1998 as part of a wider rationalisation of English statute law, but later anti-slavery legislation remains in
force.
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
Nawabs of Bengal and Murshidabad
After the defeat at Battle of Buxar and grant of the Diwani (revenue collection) of Bengal by the then Mughal Emperor Shah Alam II, to the British East India
Company in August 1765 and the appointment of Warren Hastings by the East India Company as their first Governor General of Bengal in 1773, the Nawabs authority
became restricted. By 1773, British East India company asserted much authority and formed the Bengal Presidency over areas ruled by the Nawabs i.e. the Bengal
subah, along with some other regions and abolished the system of Dual Government. In 1793 (during Nawab Mubarak ud - Daulah's reign), the Nizamat (military
power, civil and criminal justice) was abolished, British East India company thus annexed this former Mughal province as part of their empire and took complete
control of the region, and the Nawabs of Bengal became mere pensioners of the British East India Company. All the Diwan offices except the Diwan Ton were also
abolished.
</item 11>

<item 12>
Samurai
Emperor Meiji abolished the samurai's right to be the only armed force in favor of a more modern, western-style, conscripted army in 1873. Samurai became
Shizoku (士族) who retained some of their salaries, but the right to wear a katana in public was eventually abolished along with the right to execute commoners
who paid them disrespect. The samurai finally came to an end after hundreds of years of enjoyment of their status, their powers, and their ability to shape the
government of Japan. However, the rule of the state by the military class was not yet over. In defining how a modern Japan should be, members of the Meiji
government decided to follow the footsteps of the United Kingdom and Germany, basing the country on the concept of noblesse oblige. Samurai were not a political
force under the new order. With the Meiji reforms in the late 19th century, the samurai class was abolished, and a western-style national army was established.
The Imperial Japanese Armies were conscripted, but many samurai volunteered as soldiers, and many advanced to be trained as officers.
</item 12>

<item 13>
Hicky's Bengal Gazette
Hicky's Bengal Gazette or the Original Calcutta General Advertiser was an English language weekly newspaper published in Kolkata (then Calcutta), the capital of
British India. It was the first newspaper printed in Asia, and was published for two years, before the East India Company seized the newspaper's types and
printing press. Founded by James Augustus Hicky, a highly eccentric Irishman who had previously spent two years in jail for debt, the newspaper was a strong
critic of the administration of the Governor General Warren Hastings. The newspaper was important for its provocative journalism well before its time and its
fight for free expression in India.
</item 13>

<item 14>
Society of Communist Czechoslovakia
Czechoslovakia, of all the East European countries, entered the postwar era with a relatively balanced social structure and an equitable distribution of
resources. Despite some poverty, overall it was a country of relatively well-off workers, small-scale producers, farmers, and a substantial middle class. Nearly
half the population was in the middle-income bracket. Ironically, perhaps, it was balanced and relatively prosperous Czechoslovakia that carried nationalization
and income redistribution further than any other East European country. By the mid-1960s, the complaint was that leveling had gone too far. Earning
differentials between blue-collar and white-collar workers were lower than in any other country in Eastern Europe. Further, equitable income distribution was
combined in the late 1970s with relative prosperity. Along with East Germany and Hungary, Czechoslovakia enjoyed one of the highest standards of living of any
of the Warsaw Pact countries through the 1980s.
</item 14>

<item 15>
Australia
In 2015, the Commonwealth Parliament abolished self-government, integrating Norfolk Island into the Australian tax and welfare systems and replacing its
legislative assembly with a council. Macquarie Island is administered by Tasmania, and Lord Howe Island by New South Wales.
</item 15>

<item 16>
Tanzania
IndyMac reported that during April 2008, Moody's and Standard & Poor's downgraded the ratings on a significant number of Mortgage-backed security (MBS) bonds
including $160 million of those issued by IndyMac and which the bank retained in its MBS portfolio. IndyMac concluded that these downgrades would have
negatively impacted the Company's risk-based capital ratio as of June 30, 2008. Had these lowered ratings been in effect at March 31, 2008, IndyMac concluded
that the bank's capital ratio would have been 9.27% total risk-based. IndyMac warned that if its regulators found its capital position to have fallen below
"well capitalized" (minimum 10% risk-based capital ratio) to "adequately capitalized" (8–10% risk-based capital ratio) the bank might no longer be able to use
brokered deposits as a source of funds.
</item 16>

<item 17>
Partition of India
Abul Kalam Azad expressed concern over the likelihood of violent riots, to which Mountbatten replied:At least on this question I shall give you complete
assurance. I shall see to it that there is no bloodshed and riot. I am a soldier and not a civilian. Once the partition is accepted in principle, I shall issue
orders to see that there are no communal disturbances anywhere in the country. If there should be the slightest agitation, I shall adopt the sternest measures
to nip the trouble in the bud. Jagmohan has stated that this and what followed shows the "glaring" "failure of the government machinery".On 3 June 1947, the
partition plan was accepted by the Congress Working Committee. Boloji states that in Punjab there were no riots but there was communal tension, while Gandhi was
reportedly isolated by Nehru and Patel and observed maun vrat (day of silence). Mountbatten visited Gandhi and said he hoped that he would not oppose the
partition, to which Gandhi wrote the reply: "Have I ever opposed you?
</item 17>

<item 18>
Myanmar
Under British administration, Myanmar was the second-wealthiest country in South-East Asia. It had been the world's largest exporter of rice. Myanmar also had a
wealth of natural and labour resources. British Burma began exporting crude oil in 1853, making it one of the earliest petroleum producers in the world. It
produced 75% of the world's teak and had a highly literate population. The wealth was however, mainly concentrated in the hands of Europeans. In 1930s,
agricultural production fell dramatically as international rice prices declined, and did not recover for several decades.
</item 18>

<item 19>
Dissolution of the Soviet Union
On December 7, 1989, the Communist Party of Lithuania under the leadership of Algirdas Brazauskas, split from the Communist Party of the Soviet Union and
abandoned its claim to have a constitutional ``leading role ''in politics. A smaller loyalist faction of the Communist Party, headed by hardliner Mykolas
Burokevičius, was established and remained affiliated with the CPSU. However, Lithuania's governing Communist Party was formally independent from Moscow's
control -- a first for Soviet Republics and a political earthquake that prompted Gorbachev to arrange a visit to Lithuania the following month in a futile
attempt to bring the local party back under control. The following year, the Communist Party lost power altogether in multiparty parliamentary elections which
had caused Vytautas Landsbergis to become the first non-Communist president of Lithuania since its forced incorporation into the USSR.
</item 19>

<item 20>
Ramananda College
Ramananda College is an institution of higher education situated at Bishnupur, Bankura district, in the state of West Bengal, India. It is the only
co-educational degree college at the headquarters of Bishnupur subdivision.
</item 20>

<item 21>
Indian National Army
Under Bose's leadership, the INA drew ex-prisoners and thousands of civilian volunteers from the Indian expatriate population in Malaya (present - day Malaysia)
and Burma. This second INA fought along with the Imperial Japanese Army against the British and Commonwealth forces in the campaigns in Burma, in Imphal and at
Kohima, and later against the successful Burma Campaign of the Allies.
</item 21>

<item 22>
First Anglo-Burmese War
Fifteen thousand European and Indian soldiers died, together with an unknown number of Burmese military and civilian casualties. The high cost of the campaign
to the British, 5–13 million pounds sterling (£413 million – £1.07 billion as of 2018), contributed to a severe economic crisis in British India which cost the
East India Company its remaining privileges.For the Burmese Empire, it was the beginning of the end of their independence. The Third Burmese Empire, for a brief
time the terror of British India, was crippled and no longer a threat to the eastern frontier of British India. The Burmese would be crushed for years to come
by repaying the heavy indemnity of one million pounds (then US$5 million), a large sum at that time. The British would wage two more wars against a
much-weakened Burma, and swallow up the entire country by 1885.
</item 22>

<item 23>
Abolition of Corporal Punishment Act, 1997
The Abolition of Corporal Punishment Act, 1997 (Act No. 33 of 1997) is an act of the Parliament of South Africa that abolished judicial corporal punishment. It
followed the Constitutional Court's 1995 decision in the case of S v Williams and Others that caning of juveniles was unconstitutional. Although the ruling in S
v Williams was limited to the corporal punishment of males under the age of 21, Justice Langa mentioned in dicta that there was a consensus that corporal
punishment of adults was also unconstitutional.
</item 23>

<item 24>
Mali
Until the military coup of 22 March 2012 and a second military coup in December 2012, Mali was a constitutional democracy governed by the Constitution of 12
January 1992, which was amended in 1999. The constitution provides for a separation of powers among the executive, legislative, and judicial branches of
government. The system of government can be described as "semi-presidential". Executive power is vested in a president, who is elected to a five-year term by
universal suffrage and is limited to two terms.
</item 24>

<item 25>
Indian Rebellion of 1857
In the Punjab, the Sikhs crucially helped the British by providing both soldiers and support. The large princely states (Hyderabad, Mysore, Travancore, and
Kashmir), as well as the smaller ones of Rajputana, did not join the rebellion, serving the British, in the words of Governor - General Lord Canning, as
``breakwaters in a storm. ''
</item 25>

<item 26>
Cornwall Council
On 5 December 2007, the Government confirmed that Cornwall was one of five councils that would move to unitary status. This was enacted by statutory instrument
as part of the 2009 structural changes to local government in England, The changes took effect on 1 April 2009. On that date the six districts and Cornwall
County Council were abolished and were replaced by Cornwall Council.
</item 26>

<item 27>
Assam Football Association
Assam Football Association was formed in 1951, but the game of football has been played since before independence of India. The game of Football was introduced
by and an institution and some individual persons. It is affiliated to the All India Football Federation, Assam council of sports and Assam Olympic association.
The association controls men and women football game in the state of Assam. The game of football is very much popular in the four district viz. Dibrugarh,
Kokrajhar, Karbi Anglong and Dima Hasao. The team of Association member is four years. The Nature of election of office bearers is based on the affiliated
district units of football to Assam Football Association.
</item 27>

<item 28>
Bihar Province
Bihar Province was a province of British India, created in 1936 by the partition of the Bihar and Orissa Province.
</item 28>

<item 29>
Quit India Movement
The Quit India Movement or the India August Movement, was a movement launched at the Bombay session of the All - India Congress Committee by Mahatma Gandhi on 8
August 1942, during World War II, demanding an end to British Rule of India. The Cripps Mission had failed, and on 8 August 1942, Gandhi made a call to Do or
Die in his Quit India speech delivered in Bombay at the Gowalia Tank Maidan. The All - India Congress Committee launched a mass protest demanding what Gandhi
called ``An Orderly British Withdrawal ''from India. Even though it was wartime, the British were prepared to act. Almost the entire leadership of the INC was
imprisoned without trial within hours of Gandhi's speech. Most spent the rest of the war in prison and out of contact with the masses. The British had the
support of the Viceroy's Council (which had a majority of Indians), of the All India Muslim League, the princely states, the Indian Imperial Police, the British
Indian Army and the Indian Civil Service. Many Indian businessmen profiting from heavy wartime spending did not support the Quit India Movement.
</item 29>

<item 30>
Mandal Commission
The Mandal Commission was established in India in 1979 by the Janata Party government under Prime Minister Morarji Desai with a mandate to ``identify the
socially or educationally backward. ''It was headed by Indian parliamentarian B.P. Mandal to consider the question of seat reservations and quotas for people to
redress caste discrimination, and used eleven social, economic, and educational indicators to determine backwardness. In 1980, the commission's report affirmed
the affirmative action practice under Indian law whereby members of Other Backward Classes (OBC), were given exclusive access to a certain portion of government
Jobs and slots in public universities, and recommended changes to these quotas, by 27% Mobilization on caste lines had followed the political empowerment of
ordinary citizens by the constitution of free India that allowed common people to politically assert themselves through the right to vote.
</item 30>

<item 31>
American Indian Wars
When the British made peace with the Americans in the Treaty of Paris (1783), they ceded a vast amount of Native American territory (without the consent of the
indigenous peoples) to the United States. The United States treated the Native Americans who had fought with the British as enemy allies, a conquered people who
had lost their land. The federal government of the United States was eager to expand, and the national government did so by purchasing Native American land in
treaties and through warfare.
</item 31>

<item 32>
Quit India Movement
Many Indian businessmen profiting from heavy wartime spending did not support the Quit India Movement. Many students paid more attention to Subhas Chandra Bose,
who was in exile and supporting the Axis Powers. The only outside support came from the Americans, as President Franklin D. Roosevelt pressured Prime Minister
Winston Churchill to give in to some of the Indian demands. The Quit India campaign was effectively crushed. The British refused to grant immediate
independence, saying it could happen only after the war had ended.
</item 32>

<item 33>
President's rule
The article was used for the first time in Uttar Pradesh 1954. It was also used in the state of Patiala and East Punjab States Union (PEPSU) and during the
Vimochana Samaram to dismiss the democratically elected Communist state government of Kerala on 31 July 1959. In the 1970s and 1980s, it was common for the
central government to dismiss state governments led by opposition parties. The Indira Gandhi regime and post-emergency Janata Party were noted for this
practice. Indira Gandhi's government between 1966 and 1977 is known to have imposed President's rule 39 times in different states. Similarly, the Janata Party
which came to power after the emergency issued President's rule in 9 states which were ruled by Congress.
</item 33>

<item 34>
Banipur Mahila Mahavidyalaya
Banipur Mahila Mahavidyalaya, established in 1999, is a women's college in Banipur, Habra, West Bengal. It offers undergraduate courses in arts, commerce and
sciences. It is affiliated to West Bengal State University.
</item 34>

<item 35>
Partition of India
"Within British India, the border between India and Pakistan (the Radcliffe Line) was determined by a British Government-commissioned report prepared under the
chairmanship of a London barrister, Sir Cyril Radcliffe. Pakistan came into being with two non-contiguous enclaves, East Pakistan (today Bangladesh) and West
Pakistan, separated geographically by India. India was formed out of the majority Hindu regions of British India, and Pakistan from the majority Muslim areas.
</item 35>

<item 36>
Governor-General of India
Viceroy and Governor - General of India Standard of the Governor - General Louis Mountbatten, the last Viceroy of India & the first Governor - General during
the dominion period Style His Excellency Residence Viceroy's House Appointer East India Company (to 1858) Emperor of India (from 1858) Formation 20 October 1774
First holder Warren Hastings Final holder Chakravarthi Rajagopalachari Abolished 26 January 1950
</item 36>

<item 37>
Chota Nagpur Division
Chota Nagpur Division became part of the new province of Bihar and Orissa when it was created in 1912. In 1936 the province was split into the separate
provinces of Bihar and Orissa, and the princely states were placed under the authority of the Eastern States Agency.
</item 37>

<item 38>
East India Company
By 1803, at the height of its rule in India, the British East India company had a private army of about 260,000 -- twice the size of the British Army, with
Indian revenues of £13,464,561, and expenses of £14,017,473. The company eventually came to rule large areas of India with its private armies, exercising
military power and assuming administrative functions. Company rule in India effectively began in 1757 and lasted until 1858, when, following the Indian
Rebellion of 1857, the Government of India Act 1858 led to the British Crown's assuming direct control of the Indian subcontinent in the form of the new British
Raj.
</item 38>

<item 39>
Subsidiary alliance
It was framed by Lord Wellesley, British Governor - General in India from 1798 to 1805. Early in his governorship, Wellesley adopted a policy of
non-intervention in the princely states, but he later adopted the policy of forming subsidiary alliances, which played a major role in the expansion of British
rule in India.
</item 39>

<item 40>
Partition of Bengal (1905)
Due to these political protests, the two parts of Bengal were reunited on 12 December 1911. A new partition which divided the province on linguistic, rather
than religious grounds followed, with the Hindi, Oriya and Assamese areas separated to form separate administrative units: Bihar and Orissa Province was created
to the west, and Assam Province to the east. The administrative capital of British India was moved from Calcutta to New Delhi as well.
</item 40>

<item 41>
British Empire
The pro-decolonisation Labour government, elected at the 1945 general election and led by Clement Attlee, moved quickly to tackle the most pressing issue facing
the empire: that of Indian independence. India's two major political parties—the Indian National Congress and the Muslim League—had been campaigning for
independence for decades, but disagreed as to how it should be implemented. Congress favoured a unified secular Indian state, whereas the League, fearing
domination by the Hindu majority, desired a separate Islamic state for Muslim-majority regions. Increasing civil unrest and the mutiny of the Royal Indian Navy
during 1946 led Attlee to promise independence no later than 1948. When the urgency of the situation and risk of civil war became apparent, the newly appointed
(and last) Viceroy, Lord Mountbatten, hastily brought forward the date to 15 August 1947. The borders drawn by the British to broadly partition India into Hindu
and Muslim areas left tens of millions as minorities in the newly independent states of India and Pakistan. Millions of Muslims subsequently crossed from India
to Pakistan and Hindus vice versa, and violence between the two communities cost hundreds of thousands of lives.
</item 41>

<item 42>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of two provinces, Bengal and the Punjab, based on district-wise Hindu or Muslim majorities. The boundary demarcating India and
Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil Service, the
railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in the
dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into existence
at midnight on 14 -- 15 August 1947.
</item 42>

<item 43>
Ajit Kumar Panja
Ajit Kumar Panja (13 September 1936 – 14 November 2008) was a Union minister of state in the Government of India. He was a member of Indian National Congress
party but left it to join Trinamool Congress. He was born in Calcutta, and studied law at the Scottish Church College, Calcutta and at the Lincoln's Inn. A
lawyer by profession, he authored many books. He was also a stage actor who enacted the role of Ramakrishna Paramahansa in Kolkata.
</item 43>

<item 44>
Azerbaijan People's Government
This militia started a bloodless coup on November 18, 1945 and by November 21, 1945 they had captured all remaining government posts in the province, and
Iranian Azerbaijan "became an autonomous republic under the direction of a 39-member national executive committee".  The reality of the power seems to have been
exercised by Mohammed Biriya, the Minister of Propaganda and head of the local secret police.At the same time, the US was steadily increasing its military
assistance to the Iranian government. Under pressure by the Western powers, the Soviet Union revoked its support of the newly created state and the Iranian
military succeeded in re-establishing Iranian rule in November 1946. According to Tadeusz Swietochowski:
</item 44>

<item 45>
Haringhata (community development block)
Haringhata is a community development block that forms an administrative division in Kalyani subdivision of Nadia district in the Indian state of West Bengal.
</item 45>

<item 46>
Permanent Settlement
The Permanent Settlement was introduced first in Bengal and Bihar, and then in the south district of Madras and Varanasi. The system eventually spread all over
northern India by a series of regulations dated 1 May 1793. These regulations remained in place until the Charter Act of 1833. The other two systems prevalent
in India were The Ryotwari System and The Mahalwari System.
</item 46>

<item 47>
East India Company
During its first century of operation, the focus of the company was trade, not the building of an empire in India. Company interests turned from trade to
territory during the 18th century as the Mughal Empire declined in power and the East India Company struggled with its French counterpart, the French East India
Company (Compagnie française des Indes orientales) during the Carnatic Wars of the 1740s and 1750s. The battles of Plassey and Buxar, in which the British
defeated the Bengali powers, left the company in control of Bengal and a major military and political power in India. In the following decades it gradually
increased the extent of the territories under its control, controlling the majority of the Indian subcontinent either directly or indirectly via local puppet
rulers under the threat of force by its Presidency armies, much of which were composed of native Indian sepoys.
</item 47>

<item 48>
History of India
After this victory, Nader captured and sacked Delhi, carrying away many treasures, including the Peacock Throne. The Mughal dynasty was reduced to puppet rulers
by 1757. The remnants of the Mughal dynasty were finally defeated during the Indian Rebellion of 1857, also called the 1857 War of Independence, and the remains
of the empire were formally taken over by the British while the Government of India Act 1858 let the British Crown assume direct control of India in the form of
the new British Raj.
</item 48>

<item 49>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of three provinces, Assam, Bengal and the Punjab, based on district - wide Hindu or Muslim majorities. The boundary demarcating
India and Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil
Service, the railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in
the dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into
existence at midnight on 14 -- 15 August 1947.
</item 49>

<item 50>
Marichjhanpi
Marichjhanpi is an island set in the mangrove forests of the Sundarbans in West Bengal, India. It is mostly remembered today for the incident in 1979 when the
newly elected Communist Party of India (Marxist) government of West Bengal forcibly evicted thousands of Bengali refugees who had settled on the island. The
government's actions resulted in the deaths of many refugees; although the exact number is unknown, researchers believe that at least several hundred people
died from police brutality, disease and starvation. The Marichjhanpi massacre forms the backdrop of Amitav Ghosh's novel, "The Hungry Tide."
</item 50>

<item 51>
Federalism
In Brazil, the fall of the monarchy in 1889 by a military coup d'état led to the rise of the presidential system, headed by Deodoro da Fonseca. Aided by
well-known jurist Ruy Barbosa, Fonseca established federalism in Brazil by decree, but this system of government would be confirmed by every Brazilian
constitution since 1891, although some of them would distort some of the federalist principles. The 1937 Constitution, for example, granted the federal
government the authority to appoint State Governors (called interventors) at will, thus centralizing power in the hands of President Getúlio Vargas. Brazil also
uses the Fonseca system to regulate interstate trade. Brazil is one of the biggest federal governments.
</item 51>

<item 52>
History of India
The empire went into decline thereafter. The Mughals suffered several blows due to invasions from Marathas and Afghans. During the decline of the Mughal Empire,
several smaller states rose to fill the power vacuum and themselves were contributing factors to the decline. In 1737, the Maratha general Bajirao of the
Maratha Empire invaded and plundered Delhi. Under the general Amir Khan Umrao Al Udat, the Mughal Emperor sent 8,000 troops to drive away the 5,000 Maratha
cavalry soldiers. Baji Rao, however, easily routed the novice Mughal general and the rest of the imperial Mughal army fled. In 1737, in the final defeat of
Mughal Empire, the commander-in-chief of the Mughal Army, Nizam-ul-mulk, was routed at Bhopal by the Maratha army. This essentially brought an end to the Mughal
Empire. In 1739, Nader Shah, emperor of Iran, defeated the Mughal army at the Battle of Karnal.
</item 52>

<item 53>
Ministry of Public Enterprises (West Bengal)
The Ministry of Public Enterprises of West Bengal is a Bengal government ministry. It is a ministry which mainly exercises administrative control over a large
number of undertakings in the State sector, so that a co-ordinated policy for their betterment could be implemented. At present 24 Enterprises are under the
administrative control of this department.
</item 53>

<item 54>
Modern history
The Maratha states, following the Anglo-Maratha wars, eventually lost to the British East India Company in 1818 with the Third Anglo-Maratha War. The rule
lasted until 1858, when, after the Indian rebellion of 1857 and consequent of the Government of India Act 1858, the British government assumed the task of
directly administering India in the new British Raj. In 1819 Stamford Raffles established Singapore as a key trading post for Britain in their rivalry with the
Dutch. However, their rivalry cooled in 1824 when an Anglo-Dutch treaty demarcated their respective interests in Southeast Asia. From the 1850s onwards, the
pace of colonization shifted to a significantly higher gear.
</item 54>

<item 55>
Central African Republic
In the Ubangi-Shari Territorial Assembly election in 1957, MESAN captured 347,000 out of the total 356,000 votes, and won every legislative seat, which led to
Boganda being elected president of the Grand Council of French Equatorial Africa and vice-president of the Ubangi-Shari Government Council. Within a year, he
declared the establishment of the Central African Republic and served as the country's first prime minister. MESAN continued to exist, but its role was limited.
After Boganda's death in a plane crash on 29 March 1959, his cousin, David Dacko, took control of MESAN and became the country's first president after the CAR
had formally received independence from France. Dacko threw out his political rivals, including former Prime Minister and Mouvement d'évolution démocratique de
l'Afrique centrale (MEDAC), leader Abel Goumba, whom he forced into exile in France. With all opposition parties suppressed by November 1962, Dacko declared
MESAN as the official party of the state.
</item 55>

<item 56>
Qing dynasty
In the wake of these external defeats, the Guangxu Emperor initiated the Hundred Days' Reform of 1898. Newer, more radical advisers such as Kang Youwei were
given positions of influence. The emperor issued a series of edicts and plans were made to reorganize the bureaucracy, restructure the school system, and
appoint new officials. Opposition from the bureaucracy was immediate and intense. Although she had been involved in the initial reforms, the empress dowager
stepped in to call them off, arrested and executed several reformers, and took over day-to-day control of policy. Yet many of the plans stayed in place, and the
goals of reform were implanted.
</item 56>

<item 57>
Slavery in the British and French Caribbean
William Wilberforce's Slave Trade Act 1807 abolished the slave trade in the British Empire. It was not until the Slavery Abolition Act 1833 that the institution
finally was abolished, but on a gradual basis. Since slave owners in the various colonies (not only the Caribbean) were losing their unpaid labourers, the
government set aside £20 million for compensation but it did not offer the former slaves reparations.
</item 57>

<item 58>
Reserve Bank of India
The Reserve Bank of India (RBI) is India's central banking institution, which controls the monetary policy of the Indian rupee. It commenced its operations on 1
April 1935 during the British Rule in accordance with the provisions of the Reserve Bank of India Act, 1934. The original share capital was divided into shares
of 100 each fully paid, which were initially owned entirely by private shareholders. Following India's independence on 15 August 1947, the RBI was nationalised
on 1 January 1949.
</item 58>

<item 59>
Bank of America
In 2004, Bank of America announced it would purchase Boston - based bank FleetBoston Financial for $47 billion in cash and stock. By merging with Bank of
America, all of its banks and branches were given the Bank of America logo. At the time of merger, FleetBoston was the seventh largest bank in United States
with $197 billion in assets, over 20 million customers and revenue of $12 billion. Hundreds of FleetBoston workers lost their jobs or were demoted, according to
The Boston Globe.
</item 59>

<item 60>
C. W. W. Kannangara
As Minister of Education Kannagara was placed in charge of implementing the recommendations. Among the reforms he introduced, which came into operation on 1
October 1945, were to make education free of charge for all students, to ensure that every student was provided with instruction in the religion of his / her
parents, to prevent teachers from been exploited by managers of schools by having their wages paid directly by the government and to make adequate provisions
for adult education in the country.
</item 60>

<item 61>
Punjab, Pakistan
Maharaja Ranjit Singh's death in the summer of 1839 brought political chaos and the subsequent battles of succession and the bloody infighting between the
factions at court weakened the state. Relationships with neighbouring British territories then broke down, starting the First Anglo-Sikh War; this led to a
British official being resident in Lahore and the annexation in 1849 of territory south of the Satluj to British India. After the Second Anglo-Sikh War in 1849,
the Sikh Empire became the last territory to be merged into British India. In Jhelum 35 British soldiers of HM XXIV regiment were killed by the local resistance
during the Indian Rebellion of 1857.[citation needed]
</item 61>

<item 62>
Modern history
The development of New Imperialism saw the conquest of nearly all eastern hemisphere territories by colonial powers. The commercial colonization of India
commenced in 1757, after the Battle of Plassey, when the Nawab of Bengal surrendered his dominions to the British East India Company, in 1765, when the Company
was granted the diwani, or the right to collect revenue, in Bengal and Bihar, or in 1772, when the Company established a capital in Calcutta, appointed its
first Governor-General, Warren Hastings, and became directly involved in governance.
</item 62>

<item 63>
Somalis
Following World War II, Britain retained control of both British Somaliland and Italian Somaliland as protectorates. In 1945, during the Potsdam Conference, the
United Nations granted Italy trusteeship of Italian Somaliland, but only under close supervision and on the condition — first proposed by the Somali Youth
League (SYL) and other nascent Somali political organizations, such as Hizbia Digil Mirifle Somali (HDMS) and the Somali National League (SNL) — that Somalia
achieve independence within ten years. British Somaliland remained a protectorate of Britain until 1960.
</item 63>

<item 64>
British Raj
The British Raj (/ rɑːdʒ /; from rāj, literally, ``rule ''in Hindustani) was the rule by the British Crown in the Indian subcontinent between 1858 and 1947. The
rule is also called Crown rule in India, or direct rule in India. The region under British control was commonly called British India or simply India in
contemporaneous usage, and included areas directly administered by the United Kingdom, which were collectively called British India, and those ruled by
indigenous rulers, but under British tutelage or paramountcy, and called the princely states. The de facto political amalgamation was also called the Indian
Empire and after 1876 issued passports under that name. As India, it was a founding member of the League of Nations, a participating nation in the Summer
Olympics in 1900, 1920, 1928, 1932, and 1936, and a founding member of the United Nations in San Francisco in 1945.
</item 64>

<item 65>
Jyoti Basu
In 1970, he narrowly escaped an assassination attempt at the Patna railway station. Though CPI(M) became the single largest party in the assembly elections in
1971, the party was refused the chance to form a ministry and presidents' Rule was imposed in West Bengal.
</item 65>

<item 66>
New Delhi
Calcutta (now Kolkata) was the capital of India during the British Raj until December 1911. Calcutta had become the epicenter of the nationalist movements since
the late nineteenth century led to the Partition of Bengal by then Viceroy of British India Lord Curzon. This created massive political and religious upsurge
including political assassinations of British officials in Calcutta. The anti-colonial sentiments amongst public leading to complete boycott of British goods
forced the colonial government to reunite the Bengal partition and immediate shift of the capital to New Delhi.
</item 66>

<item 67>
History of Kolkata
Kolkata, formerly known as Calcutta in English, is the capital of the Indian state of West Bengal and is located in eastern India on the east bank of the River
Hooghly. The city was a colonial city developed by the British East India Company and then by the British Empire. Kolkata was the capital of the British Indian
empire until 1911 when the capital was relocated to Delhi. Kolkata grew rapidly in the 19th century to become the second city of the British Empire. This was
accompanied by the development of a culture that fused European philosophies with Indian tradition.
</item 67>

<item 68>
Bank of America Home Loans
On January 11, 2008, Bank of America announced that it planned to purchase Countrywide Financial for $4.1 billion in stock. On June 5, 2008, Bank of America
Corporation announced it had received approval from the Board of Governors of the Federal Reserve System to purchase Countrywide Financial Corporation. Then, on
June 25, 2008, Countrywide announced it had received the approval of 69% of its shareholders to the planned merger with Bank of America. On July 1, 2008, Bank
of America Corporation completed its purchase of Countrywide Financial Corporation. In 1997, Countrywide had spun off Countrywide Mortgage Investment as an
independent company called IndyMac Bank. Federal regulators seized IndyMac on July 11, 2008, after a week - long bank run.
</item 68>

<item 69>
Bank of England
In 1998, it became an independent public organisation, wholly owned by the Treasury Solicitor on behalf of the government, with independence in setting monetary
policy.
</item 69>

<item 70>
Secretary of State for India
The Secretary of State for India or India Secretary was the British Cabinet minister and the political head of the India Office responsible for the governance
of the British Raj (India), Aden, and Burma. The post was created in 1858 when the East India Company's rule in Bengal ended and India except for the Princely
States was brought under the direct administration of the government in London, beginning the official colonial period under the British Empire.
</item 70>

<item 71>
Indian Rebellion of 1857
After the outbreak of the mutiny in Meerut, the rebels very quickly reached Delhi and declared its 81 - year - old Mughal ruler, Bahadur Shah Zafar, as Emperor
of Hindustan. Soon, they also captured large tracts of the North - Western Provinces and Awadh (Oudh). The East India Company's response came rapidly as well.
With help from reinforcements, Kanpur was retaken by mid-July 1857 and Delhi by the end of September. Even so, it then took the remainder of 1857 and the better
part of 1858 for the rebellion to be suppressed in Jhansi, Lucknow, and especially the Awadh countryside. Other regions of Company - controlled India -- the
Bengal Presidency, the Bombay Presidency and the Madras Presidency -- remained largely calm. In the Punjab, the Sikhs crucially helped the British by providing
both soldiers and support.
</item 71>

<item 72>
Purna Swaraj
The Congress regularly observed 26 January as the Independence Day of India -- commemorating those who campaigned for Indian independence. In 1947, the British
agreed to transfer power and political finesse to India, and 15 August became the official Independence Day. However, the new Constitution of India, as drafted
and approved by the Constituent Assembly, was mandated to take effect on 26 January 1950, to commemorate the 1930 declaration. On that day in 1950, India became
a republic. 26 January is now celebrated as Republic Day of India every year.
</item 72>

<item 73>
Indian Rebellion of 1857
Almost from the moment the first sepoys mutinied in Meerut, the nature and the scope of the Indian Rebellion of 1857 has been contested and argued over.
Speaking in the House of Commons in July 1857, Benjamin Disraeli labelled it a 'national revolt' while Lord Palmerston, the Prime Minister, tried to downplay
the scope and the significance of the event as a 'mere military mutiny'. Reflecting this debate, an early historian of the rebellion, Charles Ball, used the
word mutiny in his title, but labelled it a 'struggle for liberty and independence as a people' in the text. Historians remain divided on whether the rebellion
can properly be considered a war of Indian independence or not, although it is popularly considered to be one in India. Arguments against include:
</item 73>

<item 74>
Myanmar
In 1988, unrest over economic mismanagement and political oppression by the government led to widespread pro-democracy demonstrations throughout the country
known as the 8888 Uprising. Security forces killed thousands of demonstrators, and General Saw Maung staged a coup d'état and formed the State Law and Order
Restoration Council (SLORC). In 1989, SLORC declared martial law after widespread protests. The military government finalised plans for People's Assembly
elections on 31 May 1989. SLORC changed the country's official English name from the "Socialist Republic of the Union of Burma" to the "Union of Myanmar" in
1989.
</item 74>

<item 75>
Akhter Husain
Akhter Husain was born on 1st August 1902 at Burhanpur (Central Province India) and received his early education from Hakimia High School, Burhanpur before
proceeding to MAO College at Aligarh (which later became Aligarh Muslim University), graduating later from Allahbad University. He was selected for the
prestigious Indian Civil Service in 1924 and completed his education and training at St. John's College, Cambridge, England. Upon return from England, he was
posted to serve in the province of Punjab in 1926. He served in various administrative positions in different districts of the province, before being appointed
as Under Secretary in the Government of India in 1930. He returned to Provincial administration in 1936. Akhter Husain received a British government award of
Order of the British Empire (OBE) on 1 January 1944 for his groundbreaking work of settlement in the district of Gurgaon in Punjab in 1943. He was appointed
Chief Secretary in the undivided Punjab in 1946, a position he occupied during the partition of British India.
</item 75>

<item 76>
States of Germany
These states were gradually de facto abolished and reduced to provinces under the Nazi regime via the Gleichschaltung process, as the states administratively
were largely superseded by the Nazi Gau system.
</item 76>

<item 77>
Behala College
Behala College, established in 1963, is an undergraduate college in Kolkata, West Bengal, India. It is affiliated with the University of Calcutta.
</item 77>

<item 78>
Thuringia
Some reordering of the Thuringian states occurred during the German Mediatisation from 1795 to 1814, and the territory was included within the Napoleonic
Confederation of the Rhine organized in 1806. The 1815 Congress of Vienna confirmed these changes and the Thuringian states' inclusion in the German
Confederation; the Kingdom of Prussia also acquired some Thuringian territory and administered it within the Province of Saxony. The Thuringian duchies which
became part of the German Empire in 1871 during the Prussian-led unification of Germany were Saxe-Weimar-Eisenach, Saxe-Meiningen, Saxe-Altenburg,
Saxe-Coburg-Gotha, Schwarzburg-Sondershausen, Schwarzburg-Rudolstadt and the two principalities of Reuss Elder Line and Reuss Younger Line. In 1920, after World
War I, these small states merged into one state, called Thuringia; only Saxe-Coburg voted to join Bavaria instead. Weimar became the new capital of Thuringia.
The coat of arms of this new state was simpler than they had been previously.
</item 78>

<item 79>
Budge Budge College
Budge Budge College, established in 1971, is an undergraduate college in Budge Budge, West Bengal, India. It is affiliated with the University of Calcutta.
</item 79>

<item 80>
Jyoti Basu
Basu was elected to the Bengal Legislative Assembly in 1946, contesting the Railway constituency. He served as the Leader of Opposition for a long time when Dr.
Bidhan Chandra Roy was the Chief Minister of West Bengal. Jyoti Basu led a number of agitations against the State Government and earned enviable popularity as a
politician particularly among the students and youth. Beside organising the movements of the Railway Labourers, he led a movement by the teachers demanding a
hike in salary. When the Communist Party of India split in 1964, Basu became one of the first nine members of the Politburo of the newly formed Communist Party
of India (Marxist). In 1967 and 1969, Basu became Deputy Chief Minister of West Bengal in the United Front governments. In 1967, after the defeat of the
Congress Government, Jyoti Basu was sworn-in as the Deputy Chief Minister under the Chief Ministership of Ajoy Mukherjee. In 1970, he narrowly escaped an
assassination attempt at the Patna railway station.
</item 80>

<item 81>
Heian period
Following Kammu's death in 806 and a succession struggle among his sons, two new offices were established in an effort to adjust the Taika-Taihō administrative
structure. Through the new Emperor's Private Office, the emperor could issue administrative edicts more directly and with more self-assurance than before. The
new Metropolitan Police Board replaced the largely ceremonial imperial guard units. While these two offices strengthened the emperor's position temporarily,
soon they and other Chinese-style structures were bypassed in the developing state. In 838 the end of the imperial-sanctioned missions to Tang China, which had
begun in 630, marked the effective end of Chinese influence. Tang China was in a state of decline, and Chinese Buddhists were severely persecuted, undermining
Japanese respect for Chinese institutions. Japan began to turn inward.
</item 81>

<item 82>
Indian Rebellion of 1857
In the Punjab, the Sikh princes crucially helped the British by providing both soldiers and support. The large princely states, Hyderabad, Mysore, Travancore,
and Kashmir, as well as the smaller ones of Rajputana, did not join the rebellion, serving the British, in the Governor - General Lord Canning's words, as
``breakwaters in a storm. ''
</item 82>

<item 83>
1937 Indian provincial elections
The final results of the elections were declared in February 1937. The Indian National Congress emerged in power in eight of the provinces - the three
exceptions being Bengal, Punjab, and Sindh. The All - India Muslim League failed to form the government in any province.
</item 83>

<item 84>
Governor-General of India
Upon independence in August 1947, the title of Viceroy was abolished. The representative of the British Sovereign became known once again as the Governor -
General. C. Rajagopalachari became the only Indian Governor - General. However, once India acquired independence, the Governor - General's role became almost
entirely ceremonial, with power being exercised on a day - to - day basis by the Indian cabinet. After the nation became a republic in 1950, the President of
India continued to perform the same functions.
</item 84>

<item 85>
Muammar Gaddafi
Libya's economy witnessed increasing privatization; although rejecting the socialist policies of nationalized industry advocated in The Green Book, government
figures asserted that they were forging "people's socialism" rather than capitalism. Gaddafi welcomed these reforms, calling for wide-scale privatization in a
March 2003 speech. In 2003, the oil industry was largely sold to private corporations, and by 2004, there was $40 billion of direct foreign investment in Libya,
a sixfold rise over 2003. Sectors of Libya's population reacted against these reforms with public demonstrations, and in March 2006, revolutionary hard-liners
took control of the GPC cabinet; although scaling back the pace of the changes, they did not halt them. In 2010, plans were announced that would have seen half
the Libyan economy privatized over the following decade. While there was no accompanying political liberalization, with Gaddafi retaining predominant control,
in March 2010, the government devolved further powers to the municipal councils.
</item 85>

<item 86>
West Pakistan
The office of Governor of West Pakistan was a largely ceremonial position but later Governors wielded some executive powers as well. The first Governor was
Mushtaq Ahmed Gurmani, who was also the last Governor of West Punjab. Ayub Khan abolished the Governor's office and instead established the Martial Law
Administrator of West Pakistan (MLA West).
</item 86>

<item 87>
Tamil Nadu State Election Commission
Tamil Nadu State Election Commission தமிழ்நாடு மாநில தேர்தல் ஆணையம் Agency overview Formed 15 July 1994 Jurisdiction Tamil Nadu Local Bodies Headquarters
Chennai Minister responsible Thiru S.P. Velumani, Minister for Municipal Administration, Rural Development, Panchayats and Panchayat Unions, Poverty Alleviation
Programmes, Rural Indebtedness, Urban and Rural Water Supply, Implementation of Special Programme Agency executives Mr. Malik Feroz Khan, I.A.S, (R), Tamil Nadu
State Election Commissioner T.S. Rajasekar, I.A.S.,, Secretary Website (1)
</item 87>

<item 88>
Indian Rebellion of 1857
The rebellion began on 10 May 1857 in the form of a mutiny of sepoys of the Company's army in the garrison town of Meerut, 40 miles northeast of Delhi (now Old
Delhi). It then erupted into other mutinies and civilian rebellions, chiefly in the upper Gangetic plain and central India, though incidents of revolt also
occurred farther north and east. The rebellion posed a considerable threat to British power in that region, and was contained only with the rebels' defeat in
Gwalior on 20 June 1858. On 1 November 1858, the British granted amnesty to all rebels not involved in murder, though they did not declare the hostilities
formally to have ended until 8 July 1859.
</item 88>

<item 89>
Nawabs of Bengal and Murshidabad
The break - up of the centralised Mughal empire by 1750, led to the creation of numerous semi-independent kingdoms (all provinces of the former Mughal empire).
Nawab Siraj ud - Daulah was defeated by the British forces of Sir Robert Clive in the Battle of Plassey in 1757. Thereafter the Nawab of Bengal became a
``puppet ruler ''depending on military support from British East India company to secure their throne. Siraj - ud - Daulah was replaced by Mir Jaffer. He was
personally led to the throne by Robert Clive, after triumph of the British in the battle. He briefly tried to re-assert his power by allying with the Dutch, but
this plan was ended by the Battle of Chinsurah.
</item 89>

<item 90>
National Commission for Scheduled Castes
The first Commission for Scheduled Castes and Scheduled Tribes was set up in August 1978 with Bhola Paswan Shastri as Chairman and other four Members. In 1990
the Commission for SCs and STs was renamed as the National Commission for Scheduled Castes and Scheduled Tribes were formed as per 1987 and it was set up as a
National Level Advisory Body to advise the Government on broad policy issues and levels of development of Scheduled Castes and Scheduled Tribes.
</item 90>

<item 91>
Postage stamps and postal history of India
Although the Indian Post Office was established in 1837, Asia's first adhesive stamp, the Scinde Dawk, was introduced in 1852 by Sir Bartle Frere, the British
East India Company's administrator of the province of Sind. The Indian postal system developed into an extensive, dependable and robust network providing
connectivity to almost all parts of India, Burma, the Straits Settlements and other areas controlled by the British East India Company (EIC). Based on the model
postal system introduced in England by the reformer, Rowland Hill, efficient postal services were provided at a low cost and enabled the smooth commercial,
military and administrative functioning of the EIC and its successor, the British Raj. The Imperial Posts co-existed with the several postal systems maintained
by various Indian states, some of which produced stamps for use within their respective dominions, while British Indian postage stamps were required for sending
mail beyond the boundaries of these states. Telegraphy and telephony made their appearance as part of the Posts before becoming separate departments. After the
Independence of India in 1947, the Indian postal service continues to function on a countrywide basis and provides many valuable, low cost services to the
public of India.
</item 91>

<item 92>
Glorious Revolution
The Revolution permanently ended any chance of Catholicism becoming re-established in England. For British Catholics its effects were disastrous both socially
and politically: Catholics were denied the right to vote and sit in the Westminster Parliament for over a century; they were also denied commissions in the
army, and the monarch was forbidden to be Catholic or to marry a Catholic, this latter prohibition remaining in force until 2015. The Revolution led to limited
tolerance for Nonconformist Protestants, although it would be some time before they had full political rights. It has been argued, mainly by Whig historians,
that James's overthrow began modern English parliamentary democracy: the Bill of Rights 1689 has become one of the most important documents in the political
history of Britain and never since has the monarch held absolute power.
</item 92>

<item 93>
French Algeria
Shortly after Louis Philippe's constitutional monarchy was overthrown in the revolution of 1848, the new government of the Second Republic ended Algeria's
status as a colony and declared in the 1848 Constitution the occupied lands an integral part of France. Three civil territories -- Alger, Oran, and Constantine
-- were organized as Departments of France (local administrative units) under a civilian government. This made them a part of France proper as opposed to a
colony. For the first time, French citizens in the civil territories elected their own councils and mayors; Muslims had to be appointed, could not hold more
than one - third of council seats, and could not serve as mayors or assistant mayors. The administration of territories outside the zones settled by colons
remained under the French Army. Local Muslim administration was allowed to continue under the supervision of French Army commanders, charged with maintaining
order in newly pacified regions, and the bureaux arabes. Theoretically, these areas were closed to European colonization.
</item 93>

<item 94>
History of India
During this period, Bengal witnessed an intellectual awakening that is in some way similar to the Renaissance in Europe during the 16th century, although
Europeans of that age were not confronted with the challenge and influence of alien colonialism. This movement questioned existing orthodoxies, particularly
with respect to women, marriage, the dowry system, the caste system, and religion. One of the earliest social movements that emerged during this time was the
Young Bengal movement, which espoused rationalism and atheism as the common denominators of civil conduct among upper caste educated Hindus. It played an
important role in reawakening Indian minds and intellect across the sub-continent.
</item 94>

<item 95>
Indian Rebellion of 1857
After the outbreak of the mutiny in Meerut, the rebels very quickly reached Delhi, whose 81 - year - old Mughal ruler, Bahadur Shah Zafar, they declared the
Emperor of Hindustan. Soon, the rebels had also captured large tracts of the North - Western Provinces and Awadh (Oudh). The East India Company's response came
rapidly as well. With help from reinforcements, Kanpur was retaken by mid-July 1857, and Delhi by the end of September. However, it then took the remainder of
1857 and the better part of 1858 for the rebellion to be suppressed in Jhansi, Lucknow, and especially the Awadh countryside. Other regions of Company
controlled India -- Bengal province, the Bombay Presidency, and the Madras Presidency -- remained largely calm. In the Punjab, the Sikh princes crucially helped
the British by providing both soldiers and support.
</item 95>

<item 96>
Statutory liquidity ratio
The SLR is commonly used to control inflation and fuel growth, by increasing or decreasing it respectively. This counter acts by decreasing or increasing the
money supply in the system respectively. Indian banks' holdings of government securities are now close to the statutory minimum that banks are required to hold
to comply with existing regulation. When measured in rupees, such holdings decreased for the first time in a little less than 40 years (since the
nationalisation of banks in 1969) in 2005 -- 06. currently it is 20 percent.
</item 96>

<item 97>
Madhusudan Mancha
Madhusudan Mancha is an auditorium in Dhakuria, Kolkata, West Bengal, India. It is named after Bengali poet Michael Madhusudan Dutt. This is controlled and
managed by the Information and Cultural Affairs Department, Government of West Bengal. This auditorium is regularly used for theatres. This auditorium is
inaugurated on 12 October 1995 by Jyoti Basu, Chief Minister of West Bengal at that time.
</item 97>

<item 98>
Queen Victoria
After the Indian Rebellion of 1857, the British East India Company, which had ruled much of India, was dissolved, and Britain's possessions and protectorates on
the Indian subcontinent were formally incorporated into the British Empire. The Queen had a relatively balanced view of the conflict, and condemned atrocities
on both sides. She wrote of "her feelings of horror and regret at the result of this bloody civil war", and insisted, urged on by Albert, that an official
proclamation announcing the transfer of power from the company to the state "should breathe feelings of generosity, benevolence and religious toleration". At
her behest, a reference threatening the "undermining of native religions and customs" was replaced by a passage guaranteeing religious freedom.
</item 98>

<item 99>
Bardoli Satyagraha
The Bardoli Satyagraha of 1928, in the state of Gujarat, India during the period of the British Raj, was a major episode of civil disobedience and revolt in the
Indian Independence Movement. The movement was eventually led by Vallabhbhai Patel, and its success gave rise to Patel becoming one of the main leaders of the
independence movement.
</item 99>

<item 100>
Warren Hastings
Warren Hastings (6 December 1732 – 22 August 1818), an English statesman, was the first Governor of the Presidency of Fort William (Bengal), the head of the
Supreme Council of Bengal, and thereby the first "de facto" Governor-General of India from 1774 to 1785. In 1787, he was accused of corruption and impeached,
but after a long trial, he was acquitted in 1795. He was made a Privy Counsellor in 1814.
</item 100>
=== END ITEM id=06ffeefdf3fe8c3b ===
