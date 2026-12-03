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

=== ITEM id=d1633cc41f10386d ===
Gold sentences and facts:
Sentence 0: Colquhoun's utilitarian approach to the problem – using a cost-benefit argument to obtain support from businesses standing to benefit – allowed him to achieve what Henry and John Fielding failed for their Bow Street detectives. Unlike the stipendiary system at Bow Street, the river police were full-time, salaried officers prohibited from taking private fees. His other contribution was the concept of preventive policing; his police were to act as a highly visible deterrent to crime by their permanent presence on the Thames. Colquhoun's innovations were a critical development leading up to Robert Peel's "new" police three decades later.
  Fact 0.0: Colquhoun's utilitarian approach to the problem used a cost-benefit argument to obtain support from businesses standing to benefit.
  Fact 0.1: Colquhoun's utilitarian approach allowed him to achieve what Henry and John Fielding failed to achieve for their Bow Street detectives.
  Fact 0.2: Unlike the stipendiary system at Bow Street, the river police were full-time, salaried officers.
  Fact 0.3: The river police were prohibited from taking private fees.
  Fact 0.4: Colquhoun's other contribution was the concept of preventive policing.
  Fact 0.5: Colquhoun's police were to act as a highly visible deterrent to crime by their permanent presence on the Thames.
  Fact 0.6: Colquhoun's innovations were a critical development leading up to Robert Peel's 'new' police three decades later.
Sentence 1: Peel was the second son of Sir Robert Peel, 1st Baronet, and his first wife Ellen (née Yates). He was the younger brother of Prime Minister Sir Robert Peel, 2nd Baronet, and the elder brother of Jonathan Peel. He was educated at Harrow and St John's College, Cambridge. Peel sat as Member of Parliament for Bossiney from 1817 to 1818, for Tamworth from 1818 to 1830, 1835 to 1837 and in 1847, for Yarmouth from 1830 to 1831 and for Cambridge University from 1831 to 1832 and served under the Duke of Wellington as Under-Secretary of State for the Home Department from 1828 to 1830 and as a Lord of the Treasury under Wellington in 1830 and again under his brother Sir Robert Peel from 1834 to 1835. In 1834 he was admitted to the Privy Council.
  Fact 1.0: Peel was the second son of Sir Robert Peel, 1st Baronet, and his first wife Ellen (née Yates).
  Fact 1.1: Peel was the younger brother of Prime Minister Sir Robert Peel, 2nd Baronet.
  Fact 1.2: Peel was the elder brother of Jonathan Peel.
  Fact 1.3: Peel was educated at Harrow.
  Fact 1.4: Peel was educated at St John's College, Cambridge.
  Fact 1.5: Peel sat as Member of Parliament for Bossiney from 1817 to 1818.
  Fact 1.6: Peel sat as Member of Parliament for Tamworth from 1818 to 1830, 1835 to 1837 and in 1847.
  Fact 1.7: Peel sat as Member of Parliament for Yarmouth from 1830 to 1831.
  Fact 1.8: Peel sat as Member of Parliament for Cambridge University from 1831 to 1832.
  Fact 1.9: Peel served under the Duke of Wellington as Under-Secretary of State for the Home Department from 1828 to 1830.
  Fact 1.10: Peel served as a Lord of the Treasury under Wellington in 1830.
  Fact 1.11: Peel served as a Lord of the Treasury again under his brother Sir Robert Peel from 1834 to 1835.
  Fact 1.12: Peel was admitted to the Privy Council in 1834.

Retrieved items:
<item 1>
Barney Miller
Barney Miller is an American sitcom set in a New York City Police Department police station on East 6th St in Greenwich Village. The series was broadcast from
January 23, 1975, to May 20, 1982, on ABC. It was created by Danny Arnold and Theodore J. Flicker. Noam Pitlik directed the majority of the episodes.
</item 1>

<item 2>
Ralph de Toledano
Ralph de Toledano (1916–2007) was a 20th-century American writer in the conservative movement in the United States throughout the second half of the 20th
century. A friend of Richard Nixon, he was a journalist and editor of "Newsweek" and the "National Review", and the author of 26 books, including two novels and
a book of poetry. Besides his political contributions, he also wrote about music, particularly jazz.
</item 2>

<item 3>
Police
Michel Foucault claims that the contemporary concept of police as a paid and funded functionary of the state was developed by German and French legal scholars
and practitioners in Public administration and Statistics in the 17th and early 18th centuries, most notably with Nicolas Delamare's Traité de la Police
("Treatise on the Police"), first published in 1705. The German Polizeiwissenschaft (Science of Police) first theorized by Philipp von Hörnigk a 17th-century
Austrian Political economist and civil servant and much more famously by Johann Heinrich Gottlob Justi who produced an important theoretical work known as
Cameral science on the formulation of police. Foucault cites Magdalene Humpert author of Bibliographie der Kameralwissenschaften (1937) in which the author
makes note of a substantial bibliography was produced of over 4000 pieces of the practice of Polizeiwissenschaft however, this maybe a mistranslation of
Foucault's own work the actual source of Magdalene Humpert states over 14,000 items were produced from the 16th century dates ranging from 1520-1850.
</item 3>

<item 4>
Father of Frankenstein
Father of Frankenstein is a 1995 novel by Christopher Bram which speculates on the last days of the life of film director James Whale. Whale directed such
groundbreaking works as the 1931 "Frankenstein" and 1933's "The Invisible Man" and was a pioneer in the horror film genre.
</item 4>

<item 5>
William Cooper Nell
William Cooper Nell (December 16, 1816 – May 25, 1874) was an African-American abolitionist, journalist, publisher, author, and civil servant of Boston,
Massachusetts, who worked for integration of schools and public facilities in the state. Writing for abolitionist newspapers "The Liberator" and "The North
Star", he helped publicize the anti-slavery cause. He published the "North Star" from 1847 to 18xx, moving temporarily to Rochester, New York.
</item 5>

<item 6>
Baynard's Castle
Baynard's Castle refers to buildings on two neighbouring sites in the City of London, between where Blackfriars station and St Paul's Cathedral now stand. The
first was a Norman fortification constructed by Ralph Baynard and demolished by King John in 1213. The second was a medieval palace built a short distance to
the southeast and destroyed in the Great Fire of London in 1666. According to Sir Walter Besant, "There was no house in [London] more interesting than this".
The original castle was built at the point where the old Roman walls and River Fleet met the River Thames, just east of what is now Blackfriars station. The
Norman castle stood for over a century before being demolished by King John in 1213. It appears to have been rebuilt after the barons' revolt, but the site was
sold in 1276 to form the precinct of the great priory of Blackfriars.
</item 6>

<item 7>
Richard Stallman
In 1985, Stallman published the GNU Manifesto, which outlined his motivation for creating a free operating system called GNU, which would be compatible with
Unix. The name GNU is a recursive acronym for "GNU's Not Unix". Soon after, he started a nonprofit corporation called the Free Software Foundation to employ
free software programmers and provide a legal infrastructure for the free software movement. Stallman is the nonsalaried president of the FSF, which is a
501(c)(3) nonprofit organization founded in Massachusetts. Stallman popularized the concept of copyleft, a legal mechanism to protect the modification and
redistribution rights for free software. It was first implemented in the GNU Emacs General Public License, and in 1989 the first program-independent GNU General
Public License (GPL) was released. By then, much of the GNU system had been completed.
</item 7>

<item 8>
Federalism
Some Christians argue that the earliest source of political federalism (or federalism in human institutions; in contrast to theological federalism) is the
ecclesiastical federalism found in the Bible. They point to the structure of the early Christian Church as described (and prescribed, as believed by many) in
the New Testament. In their arguments, this is particularly demonstrated in the Council of Jerusalem, described in Acts chapter 15, where the Apostles and
elders gathered together to govern the Church; the Apostles being representatives of the universal Church, and elders being such for the local church. To this
day, elements of federalism can be found in almost every Christian denomination, some more than others.
</item 8>

<item 9>
Bruce Davidson (photographer)
Bruce Landon Davidson (born September 5, 1933) is an American photographer. He has been a member of the Magnum Photos agency since 1958. His photographs,
notably those taken in Harlem, New York City, have been widely exhibited and published. He is known for photographing communities usually hostile to outsiders.
</item 9>

<item 10>
Alfred E. Neuman
Alfred E. Neuman is the fictitious mascot and cover boy of the American humor magazine Mad. The character's face had drifted through U.S. iconography for
decades before being claimed by Mad editor Harvey Kurtzman in 1954 and later named by the magazine's second editor Al Feldstein in 1956. Since his debut in Mad,
Neuman's likeness has appeared on the cover of all but a handful of the magazine's 550 + issues, distinguished by jug ears, a missing front tooth, and one eye
lower than the other. His face is rarely seen in profile; he has virtually always been shown in front view, directly from behind, or in silhouette.
</item 10>

<item 11>
Territory Cops
Territory Cops is an Australian factual television show that looks at the work of the police in Northern Territory, Australia. This observational documentary
series began on the Crime and Investigation Network, premiering on 11 October 2012.
</item 11>

<item 12>
Police
In 1566, the first police investigator of Rio de Janeiro was recruited. By the 17th century, most captaincies already had local units with law enforcement
functions. On July 9, 1775 a Cavalry Regiment was created in the state of Minas Gerais for maintaining law and order. In 1808, the Portuguese royal family
relocated to Brazil, because of the French invasion of Portugal. King João VI established the "Intendência Geral de Polícia" (General Police Intendancy) for
investigations. He also created a Royal Police Guard for Rio de Janeiro in 1809. In 1831, after independence, each province started organizing its local
"military police", with order maintenance tasks. The Federal Railroad Police was created in 1852.
</item 12>

<item 13>
Ford Greene
Aylsworth Crawford Greene III (born December 21, 1952) is an American attorney, political leader and former Mayor of San Anselmo, California. Greene is noted
for having successfully conducted litigation against the Church of Scientology and the Unification Church of the United States. Greene is a thrice-elected and
current San Anselmo town councilman. On December 14, 2010, he was voted unanimously by the council to the position of mayor and served in that capacity until
rotating out of the position in December 2011. In November, 2015 Greene won a third term on the council, which elected him that December to his second one-year
term as mayor.
</item 13>

<item 14>
Transportpolizei
After German reunification in 1990 the "Transportpolizei" was dissolved, with some 1200 of its personnel transferring to the (West) German "Bahnpolizei". On
April 1, 1992 the "Bahnpolizei" was taken over by the German Federal Border Guard (now called the German Federal Police).
</item 14>

<item 15>
Ole Wehus
Ole Wehus (25 June 1909 – 10 March 1947) was a Norwegian police official and member of the fascist party Nasjonal Samling who was sentenced to death penalty and
executed in 1947. He was born in Kristiansand. During the occupation of Norway by Nazi Germany he was appointed as a police officer for the Statspolitiet (State
Police, STAPO), from the spring of 1942 until the end of the war. He served most of the period in Kristiansand, where he cooperated with the Gestapo at their
local headquarters, known as Arkivet.
</item 15>

<item 16>
Sid French
Sid French (1920–1979) was a British communist activist and organiser, former Surrey district secretary of the Communist Party of Great Britain (CPGB) and the
founding general secretary of the New Communist Party of Britain.
</item 16>

<item 17>
Narinder Singh Kapany
Narinder Singh Kapany (Punjabi: ਨਰਿੰਦਰ ਸਿੰਘ) (born 31 October 1926) is an Indian - born American physicist known for his work in fibre optics. He was named as
one of the seven 'Unsung Heroes' by Fortune in their 'Businessmen of the Century' issue (1999 - 11 - 22). He is also known as ``Father of Fiber Optics ''. The
term fibre optics was coined by Singh Kapany in 1956. He is a former IOFS officer.
</item 17>

<item 18>
Colt Walker
The 1847 Colt Walker was the largest and most powerful black powder repeating handgun ever made. It was created in the mid-1840s in a collaboration between
Texas Ranger Captain Samuel Hamilton Walker (1817 -- 47) and American firearms inventor Samuel Colt (1814 -- 62), building upon the earlier Colt Paterson
design. Walker wanted a handgun that was extremely powerful at close range.
</item 18>

<item 19>
Imperialism
One key figure in the plans for what would come to be known as American Empire, was a geographer named Isiah Bowman. Bowman was the director of the American
Geographical Society in 1914. Three years later in 1917, he was appointed to then President Woodrow Wilson's inquiry in 1917. The inquiry was the idea of
President Wilson and the American delegation from the Paris Peace Conference. The point of this inquiry was to build a premise that would allow for U.S
authorship of a 'new world' which was to be characterized by geographical order. As a result of his role in the inquiry, Isiah Bowman would come to be known as
Wilson's geographer.
</item 19>

<item 20>
Tales of the Texas Rangers
Tales of the Texas Rangers is a 20th century Western old-time radio and television police procedural drama which originally aired on NBC Radio from 1950 to 1952
and later on CBS Television from 1955 to 1958. Film star Joel McCrea voiced the radio version as the fictitious Texas Ranger Jace Pearson, who uses the latest
scientific techniques to identify criminals. His faithful horse, Charcoal (or "Charky"), helps Pearson to track down the culprits. The radio shows, some of
which are available on the Internet, are reenactments of actual Texas Ranger cases.
</item 20>

<item 21>
Political party
The modern Conservative Party was created out of the 'Pittite' Tories of the early 19th century. In the late 1820s disputes over political reform broke up this
grouping. A government led by the Duke of Wellington collapsed amidst dire election results. Following this disaster Robert Peel set about assembling a new
coalition of forces. Peel issued the Tamworth Manifesto in 1834 which set out the basic principles of Conservatism; – the necessity in specific cases of reform
in order to survive, but an opposition to unnecessary change, that could lead to "a perpetual vortex of agitation". Meanwhile, the Whigs, along with free trade
Tory followers of Robert Peel, and independent Radicals, formed the Liberal Party under Lord Palmerston in 1859, and transformed into a party of the growing
urban middle-class, under the long leadership of William Ewart Gladstone.
</item 21>

<item 22>
Napoleon
His opponents learned from Napoleon's innovations. The increased importance of artillery after 1807 stemmed from his creation of a highly mobile artillery
force, the growth in artillery numbers, and changes in artillery practices. As a result of these factors, Napoleon, rather than relying on infantry to wear away
the enemy's defenses, now could use massed artillery as a spearhead to pound a break in the enemy's line that was then exploited by supporting infantry and
cavalry. McConachy rejects the alternative theory that growing reliance on artillery by the French army beginning in 1807 was an outgrowth of the declining
quality of the French infantry and, later, France's inferiority in cavalry numbers. Weapons and other kinds of military technology remained largely static
through the Revolutionary and Napoleonic eras, but 18th-century operational mobility underwent significant change.
</item 22>

<item 23>
Central Intelligence Agency
On 18 June 1948, the National Security Council issued Directive 10/2 calling for covert action against the USSR, and granting the authority to carry out covert
operations against "hostile foreign states or groups" that could, if needed, be denied by the U.S. government. To this end, the Office of Policy Coordination
was created inside the new CIA. The OPC was quite unique; Frank Wisner, the head of the OPC, answered not to the CIA Director, but to the secretaries of
defense, state, and the NSC, and the OPC's actions were a secret even from the head of the CIA. Most CIA stations had two station chiefs, one working for the
OSO, and one working for the OPC.
</item 23>

<item 24>
Ted Howard (politician)
Edwin John (Ted) Howard (18 June 1868 – 26 April 1939) was a New Zealand politician of the Labour Party, and the father of cabinet minister Mabel Howard. He had
been a prominent member of the New Zealand Socialist Party, a precursor to the Labour Party.
</item 24>

<item 25>
John W. Nyquist
John Walfrid Nyquist (born February 11, 1933) is a retired a vice admiral in the United States Navy. He was born in San Diego, California, the son of rear
admiral Nels Walfrid Nyquist and Irma Beske. He attended the University of Minnesota and United States Naval Academy, graduating from the latter in 1955. He is
a former commander of Destroyer Squadron 26, Destroyer Squadron 20, USS "Semmes" (DDG-18) and Cruiser-Destroyer Group Five. He also worked in the Office of the
Chief of Naval Operations as Assistant Deputy Chief of Naval Operations, Surface Warfare, and Assistant Chief of Naval Operations, Surface Warfare. He retired
in 1991. His awards include the Distinguished Service Medal, the Legion of Merit, the Bronze Star, the Meritorious Service Medal, the Navy Commendation Medal
two Meritorious Unit Commendations. In retirement he worked for Trex Enterprises Corporation, and is currently a defense consultant. He resides in Coronado,
California, with his wife Penelope Ann Lyon.
</item 25>

<item 26>
Police
Peel, widely regarded as the father of modern policing, was heavily influenced by the social and legal philosophy of Jeremy Bentham, who called for a strong and
centralized, but politically neutral, police force for the maintenance of social order, for the protection of people from crime and to act as a visible
deterrent to urban crime and disorder. Peel decided to standardise the police force as an official paid profession, to organise it in a civilian fashion, and to
make it answerable to the public.
</item 26>

<item 27>
Germans
Pan-Germanism's origins began in the early 19th century following the Napoleonic Wars. The wars launched a new movement that was born in France itself during
the French Revolution. Nationalism during the 19th century threatened the old aristocratic regimes. Many ethnic groups of Central and Eastern Europe had been
divided for centuries, ruled over by the old Monarchies of the Romanovs and the Habsburgs. Germans, for the most part, had been a loose and disunited people
since the Reformation when the Holy Roman Empire was shattered into a patchwork of states. The new German nationalists, mostly young reformers such as Johann
Tillmann of East Prussia, sought to unite all the German-speaking and ethnic-German (Volksdeutsche) people.
</item 27>

<item 28>
John Peter Altgeld
John Peter Altgeld (December 30, 1847 – March 12, 1902) was an American politician and the 20th Governor of Illinois, serving from 1893 until 1897. He was the
first Democrat to govern that state since the 1850s. A leading figure of the Progressive movement, Altgeld signed workplace safety and child labor laws,
pardoned three of the men convicted in the Haymarket Affair, and rejected calls in 1894 to break up the Pullman strike by force. In 1896 he was a leader of the
progressive wing of the Democratic Party, opposing President Grover Cleveland and the conservative Bourbon Democrats. He was defeated for reelection in 1896 in
an intensely fought, bitter campaign.
</item 28>

<item 29>
David Xavier Cifu
David Xavier Cifu (born July 17, 1962, New York City, New York) is an American physiatrist, researcher, and medical educator. He is the Associate Dean for
Innovation and System Integration in the School of Medicine at Virginia Commonwealth University School of Medicine, the chairman and Herman J. Flax M.D.
Professor of the Department of Physical Medicine and Rehabilitation (PM&R) at Virginia Commonwealth University (VCU) in Richmond, Virginia, staff physiatrist at
the Hunter Holmes McGuire Veterans Administration Medical Center (HHM-VAMC), founding director of the VCU-Center for Rehabilitation Science and Engineering and
senior TBI specialist in the Department of Veterans Affairs' Veterans Health Administration.
</item 29>

<item 30>
Empiricism
In the 12th century CE the Andalusian Muslim philosopher and novelist Abu Bakr Ibn Tufail (known as "Abubacer" or "Ebn Tophail" in the West) included the theory
of tabula rasa as a thought experiment in his Arabic philosophical novel, Hayy ibn Yaqdhan in which he depicted the development of the mind of a feral child
"from a tabula rasa to that of an adult, in complete isolation from society" on a desert island, through experience alone. The Latin translation of his
philosophical novel, entitled Philosophus Autodidactus, published by Edward Pococke the Younger in 1671, had an influence on John Locke's formulation of tabula
rasa in An Essay Concerning Human Understanding.
</item 30>

<item 31>
Gerald Koocher
Gerald Koocher earned an undergraduate degree in psychology from Boston University in 1968. He completed a master's degree (1970) and Ph.D. (1972) in clinical
psychology from the University of Missouri. He worked full-time at Boston's Children's Hospital from 1971 to 2001, ultimately serving as chief of psychology.
While at Boston Children's, he was an associate professor at Harvard Medical School. In June 2001 he became a professor and dean of the School of Nursing and
Health Sciences at Simmons College in Boston. He later served as associate provost at Simmons, while continuing part-time service at Boston Children's Hospital
and Harvard Medical School. He began serving as dean of the College of Science and Health at DePaul University on July 1, 2013. In September, 2018 he began
serving as Provost and Senior Vice President for Academic Affairs at Quincy College.
https://www.patriotledger.com/news/20180717/quincy-college-hires-first-ever-provost
</item 31>

<item 32>
Age of Enlightenment
The "Radical Enlightenment" promoted the concept of separating church and state, an idea that often credited to English philosopher John Locke (1632–1704).
According to his principle of the social contract, Locke said that the government lacked authority in the realm of individual conscience, as this was something
rational people could not cede to the government for it or others to control. For Locke, this created a natural right in the liberty of conscience, which he
said must therefore remain protected from any government authority.
</item 32>

<item 33>
McMillan & Wife
"McMillan & Wife" revolved around a 40-ish San Francisco police commissioner, Stuart McMillan (Rock Hudson) and his attractive, bright, affable wife Sally
(Susan Saint James), who was in her twenties. Often, the storylines featured Mac and Sally attending fashionable parties and charity benefits before solving
robberies and murders. John Schuck appeared as McMillan's likeable, somewhat bumbling aide Sgt. Charles Enright, and Nancy Walker played Mildred, the couple's
sarcastic, hard-drinking maid, both characters serving as comic relief.
</item 33>

<item 34>
Hong Kong Police Band
The Hong Kong Police Band (Abbreviation: HKPB; ) is a ceremonial unit and a police band of the Hong Kong Police Force and is used for official events. It was
established in 1954 and initially performed with the Hong Kong Police Silver Band (formed in 1951). Both bands merged to form a single band and was later
renamed the Royal Hong Kong Police Pipe Band. The Pipe Band colours is the MacIntosh tartan and was adopted in memory of a former Commissioner of Police, Mr
Duncan William MacIntosh, after which the MacIntosh Forts were also named.
</item 34>

<item 35>
Constitutional Convention (United States)
Outside the Convention in Philadelphia, there was a national convening of the Society of the Cincinnati. Washington was said to be embarrassed. The 1776 ``old
republican ''delegates like Elbridge Gerry (MA) found anything military or hereditary anathema. The Presbyterian Synod of Philadelphia and New York convention
was meeting to redefine its Confession, dropping the faith requirement for civil authority to prohibit false worship. Protestant Episcopalian Washington
attended a Roman Catholic Mass and dinner. Revolution veteran Jonas Phillips, of the Mikveh Israel Synagogue, petitioned the Convention to avoid a national oath
including belief in both Old and New Testaments. Merchants of Providence, Rhode Island, petitioned for consideration, though their Assembly had not sent a
delegation.
</item 35>

<item 36>
Friedrich Hayek
Hayek had made contact with many at the U. of Chicago in the 1940s, with Hayek's The Road to Serfdom playing a seminal role in transforming how Milton Friedman
and others understood how society works. Hayek conducted a number in influential faculty seminars while at the U. of Chicago, and a number of academics worked
on research projects sympathetic to some of Hayek's own, such as Aaron Director, who was active in the Chicago School in helping to fund and establish what
became the "Law and Society" program in the University of Chicago Law School. Hayek, Frank Knight, Friedman and George Stigler worked together in forming the
Mont Pèlerin Society, an international forum for libertarian economists. Hayek and Friedman cooperated in support of the Intercollegiate Society of
Individualists, later renamed the Intercollegiate Studies Institute, an American student organisation devoted to libertarian ideas.
</item 36>

<item 37>
Great man theory
The great man theory is a 19th - century idea according to which history can be largely explained by the impact of great men, or heroes; highly influential
individuals who, due to either their personal charisma, intelligence, wisdom, or political skill used their power in a way that had a decisive historical
impact. The theory was popularized in the 1840s by Scottish writer Thomas Carlyle, but in 1860 Herbert Spencer formulated a counter-argument that has remained
influential throughout the 20th century to the present: Spencer said that such great men are the products of their societies, and that their actions would be
impossible without the social conditions built before their lifetimes.
</item 37>

<item 38>
Gettler Boys
The Gettler Boys were a group of toxicologists who studied under or worked with Alexander Gettler, the "father of forensic toxicology in America." They included
Irving Sunshine, Arthur Tiber, Abraham Friereich and Henry Freimuth. Many Gettler Boys went on to become prominent toxicologists in their own right.
</item 38>

<item 39>
New Police Story
New Police Story is a 2004 Hong Kong action film produced and directed by Benny Chan, and also produced by and starring Jackie Chan. The film was released in
the Hong Kong on 24 September 2004. The film is a reboot of the "Police Story" series and is the fifth film in the series. "New Police Story" relies much more
on drama and heavy action than its predecessors.
</item 39>

<item 40>
Earl Pomerantz
Earl Pomerantz (born February 4, 1945 in Toronto, Ontario, Canada) is best known for his work as a television script writer. Pomerantz created the network
television series "Major Dad", "Family Man" and "Best of the West", and wrote scripts for such shows as "The Mary Tyler Moore Show", "The Bob Newhart Show",
"Taxi", "Cheers", "Newhart", "The Cosby Show" and "Major Dad". He has won two Primetime Emmy Awards, a Writers Guild of America Award, the Humanitas Prize and a
CableACE Award.
</item 40>

<item 41>
Cantonal police
The 26 cantonal police agencies and numerous municipal police agencies are the backbone of Swiss law enforcement. They are not subordinate to federal
authorities. Their commanding officers report to the head of the respective cantonal or municipal department of police, who is a member of the cantonal or
municipal governing council.
</item 41>

<item 42>
Alfred North Whitehead
Whitehead has had some influence on philosophy of business administration and organizational theory. This has led in part to a focus on identifying and
investigating the effect of temporal events (as opposed to static things) within organizations through an “organization studies” discourse that accommodates a
variety of 'weak' and 'strong' process perspectives from a number of philosophers. One of the leading figures having an explicitly Whiteheadian and
panexperientialist stance towards management is Mark Dibben, who works in what he calls "applied process thought" to articulate a philosophy of management and
business administration as part of a wider examination of the social sciences through the lens of process metaphysics. For Dibben, this allows "a comprehensive
exploration of life as perpetually active experiencing, as opposed to occasional – and thoroughly passive – happening." Dibben has published two books on
applied process thought, Applied Process Thought I: Initial Explorations in Theory and Research (2008), and Applied Process Thought II: Following a Trail Ablaze
(2009), as well as other papers in this vein in the fields of philosophy of management and business ethics.
</item 42>

<item 43>
Peter Conrad (sociologist)
Peter Conrad (born 1945, raised in New Rochelle, NY) is an American medical sociologist who has researched and published on numerous topics including ADHD, the
medicalization of deviance, the experience of illness, wellness in the workplace, genetics in the news, and biomedical enhancements.
</item 43>

<item 44>
Karl Popper
He worked in street construction for a short amount of time, but was unable to cope with the heavy labour. Continuing to attend university as a guest student,
he started an apprenticeship as cabinetmaker, which he completed as a journeyman. He was dreaming at that time of starting a daycare facility for children, for
which he assumed the ability to make furniture might be useful. After that he did voluntary service in one of psychoanalyst Alfred Adler's clinics for children.
In 1922, he did his matura by way of a second chance education and finally joined the University as an ordinary student. He completed his examination as an
elementary teacher in 1924 and started working at an after-school care club for socially endangered children. In 1925, he went to the newly founded
Pädagogisches Institut and continued studying philosophy and psychology. Around that time he started courting Josefine Anna Henninger, who later became his
wife.
</item 44>

<item 45>
Third Watch
The show was set and taped in New York City, and with an ensemble cast of characters, the storylines centered on the lives of police officers of the New York
City Police Department (NYPD) and the firefighters and paramedics of the New York City Fire Department (FDNY), all working the same fictional precinct during
the 3 pm to 11 pm shift – the 'third watch'.
</item 45>

<item 46>
Henry Ford
Although Ford did not invent the automobile or the assembly line, he developed and manufactured the first automobile that many middle-class Americans could
afford. In doing so, Ford converted the automobile from an expensive curiosity into a practical conveyance that would profoundly impact the landscape of the
20th century. His introduction of the Model T automobile revolutionized transportation and American industry. As the owner of the Ford Motor Company, he became
one of the richest and best-known people in the world. He is credited with "Fordism": mass production of inexpensive goods coupled with high wages for workers.
Ford had a global vision, with consumerism as the key to peace. His intense commitment to systematically lowering costs resulted in many technical and business
innovations, including a franchise system that put dealerships throughout most of North America and in major cities on six continents. Ford left most of his
vast wealth to the Ford Foundation and arranged for his family to control the company permanently.
</item 46>

<item 47>
Karl Popper
In 2004, philosopher and psychologist Michel ter Hark (Groningen, The Netherlands) published a book, called Popper, Otto Selz and the rise of evolutionary
epistemology, in which he claimed that Popper took some of his ideas from his tutor, the German psychologist Otto Selz. Selz never published his ideas, partly
because of the rise of Nazism, which forced him to quit his work in 1933, and the prohibition of referring to Selz' work. Popper, the historian of ideas and his
scholarship, is criticised in some academic quarters for his rejection of Plato, Hegel and Marx.
</item 47>

<item 48>
Wayne Dehart
Wayne Dehart is an American actor of film and television who has been onscreen since the 1980s. He has appeared in such films as "RoboCop 2", "A Perfect World"
and "Looper" and such television programs as "Walker, Texas Ranger", "Prison Break" and "Breaking Bad" (episode "Blood Money").
</item 48>

<item 49>
John "Hannibal" Smith
Colonel John ``Hannibal ''Smith, played by George Peppard, is a fictional character and one of the four protagonists of the 1980s action - adventure television
series The A-Team. The producers originally had James Coburn in mind to play the part of Hannibal, but it eventually ended up going to Peppard.
</item 49>

<item 50>
Los Angeles Police Department
The Los Angeles Police Department (LAPD), officially the City of Los Angeles Police Department, is the Los Angeles police department. With 9,843 officers and
2,773 civilian staff, it is the third - largest municipal police department in the United States, after the New York City Police Department and the Chicago
Police Department. The department serves an area of 498 square miles (1,290 km) and a population of 4,030,904 people.
</item 50>

<item 51>
Thomas Trantino
Thomas Trantino (born February 11, 1938) is an American convicted murderer who was sentenced to life in prison for the execution style shooting deaths in 1963
of two police officers in Lodi, New Jersey. He was sentenced to death by electrocution, which was commuted to life in prison after the death penalty was
abolished in the 1970s. This began a long battle for parole, which continued until his release from prison in 2002.
</item 51>

<item 52>
Separation of powers
The term ``tripartite system ''is commonly ascribed to French Enlightenment political philosopher Baron de Montesquieu, although he did not use such a term. In
reality he referred to`` distribution'' of powers. In The Spirit of the Laws (1748), Montesquieu described the various forms of distribution of political power
among a legislature, an executive, and a judiciary. Montesquieu's approach was to present and defend a form of government which was not excessively centralized
in all its powers to a single monarch or similar ruler, form of government known then as ``aristocracy ''. He based this model on the Constitution of the Roman
Republic and the British constitutional system. Montesquieu took the view that the Roman Republic had powers separated so that no one could usurp complete
power. In the British constitutional system, Montesquieu discerned a separation of powers among the monarch, Parliament, and the courts of law.
</item 52>

<item 53>
Batman (comic book)
Batman is an ongoing American comic book series featuring the DC Comics hero of the same name. The character first appeared in Detective Comics # 27 (cover
dated May 1939). Batman proved to be so popular that a self - titled ongoing comic book series began publication with a cover date of Spring 1940. It was first
advertised in early April 1940, one month after the first appearance of his new sidekick, Robin, the Boy Wonder.
</item 53>

<item 54>
Father of the Nation
In postcolonial Africa, "father of the nation" was a title used by many leaders both to refer to their role in the independence movement as a source of
legitimacy, and to use paternalist symbolism as a source of continued popularity. On Joseph Stalin's seventieth birthday in 1949, he was bestowed with the title
"Father of Nations" for his establishment of "people's democracies" in countries occupied by the USSR after World War II.The title "Father of the Nation" is
sometimes politically contested. The 1972 Constitution of Bangladesh declared Sheikh Mujibur Rahman to be "father of the nation". The BNP government removed
this in 2004, to the protests of the oppostition Awami League, led by Rahman's daughter Sheikh Hasina. A motion in the Parliament of Slovakia to proclaim
controversial pre-war leader Andrej Hlinka "father of the nation" barely failed in September 2007.
</item 54>

<item 55>
Joe Chill
In Batman's origin story, Joe Chill is the Gotham City mugger who murders young Bruce Wayne's parents, Dr. Thomas Wayne and Martha Wayne. The murder traumatizes
Bruce, and he swears to avenge their deaths by fighting crime as the vigilante Batman.
</item 55>

<item 56>
Founding Fathers of the United States
The newly founded country of the United States had to create a new government to replace the British Parliament. The U.S. adopted the Articles of Confederation,
a declaration that established a national government with a one - house legislature. Its ratification by all thirteen colonies gave the second Congress a new
name: the Congress of the Confederation, which met from 1781 to 1789. The Constitutional Convention took place during the summer of 1787, in Philadelphia.
Although the Convention was called to revise the Articles of Confederation, the intention from the outset for some including James Madison and Alexander
Hamilton was to create a new frame of government rather than amending the existing one. The delegates elected George Washington to preside over the Convention.
The result of the Convention was the United States Constitution and the replacement of the Continental Congress with the United States Congress.
</item 56>

<item 57>
Age of Enlightenment
In the mid-18th century, Paris became the center of an explosion of philosophic and scientific activity challenging traditional doctrines and dogmas. The
philosophic movement was led by Voltaire and Jean-Jacques Rousseau, who argued for a society based upon reason rather than faith and Catholic doctrine, for a
new civil order based on natural law, and for science based on experiments and observation. The political philosopher Montesquieu introduced the idea of a
separation of powers in a government, a concept which was enthusiastically adopted by the authors of the United States Constitution. While the Philosophes of
the French Enlightenment were not revolutionaries, and many were members of the nobility, their ideas played an important part in undermining the legitimacy of
the Old Regime and shaping the French Revolution.
</item 57>

<item 58>
Age of Enlightenment
Though much of Enlightenment political thought was dominated by social contract theorists, both David Hume and Adam Ferguson criticized this camp. Hume's essay
Of the Original Contract argues that governments derived from consent are rarely seen, and civil government is grounded in a ruler's habitual authority and
force. It is precisely because of the ruler's authority over-and-against the subject, that the subject tacitly consents; Hume says that the subjects would
"never imagine that their consent made him sovereign", rather the authority did so. Similarly, Ferguson did not believe citizens built the state, rather
polities grew out of social development. In his 1767 An Essay on the History of Civil Society, Ferguson uses the four stages of progress, a theory that was very
popular in Scotland at the time, to explain how humans advance from a hunting and gathering society to a commercial and civil society without "signing" a social
contract.
</item 58>

<item 59>
William Yates Peel
Peel was the second son of Sir Robert Peel, 1st Baronet, and his first wife Ellen (née Yates). He was the younger brother of Prime Minister Sir Robert Peel, 2nd
Baronet, and the elder brother of Jonathan Peel. He was educated at Harrow and St John's College, Cambridge. Peel sat as Member of Parliament for Bossiney from
1817 to 1818, for Tamworth from 1818 to 1830, 1835 to 1837 and in 1847, for Yarmouth from 1830 to 1831 and for Cambridge University from 1831 to 1832 and served
under the Duke of Wellington as Under-Secretary of State for the Home Department from 1828 to 1830 and as a Lord of the Treasury under Wellington in 1830 and
again under his brother Sir Robert Peel from 1834 to 1835. In 1834 he was admitted to the Privy Council.
</item 59>

<item 60>
Guillotine
Laquiante, an officer of the Strasbourg criminal court, designed a beheading machine and employed Tobias Schmidt, a German engineer and harpsichord maker, to
construct a prototype. Antoine Louis is also credited with the design of the prototype. The memoirs of the official executioner claim that King Louis XVI (an
amateur locksmith) recommended that an oblique blade be used instead of a crescent blade, lest the blade not fit all necks (ironically, the king's own was
offered up discreetly as an example). The first execution by guillotine was performed on highwayman Nicolas Jacques Pelletier on 25 April 1792. He was executed
in front of what is now the city hall of Paris (Place de l'hôtel de ville). All citizens deemed guilty of a crime punishable by death were from then on executed
there, until the scaffold was moved on 21 August to the Place du Carrousel.
</item 60>

<item 61>
History of economic thought
Milton Friedman (1912 -- 2006) of the Chicago School of Economics is one of the most influential economists of the late 20th, century, receiving the Nobel Prize
in Economics in 1976. He is known for A Monetary History of the United States (1963), in which he argued that the Great Depression was caused by the policies of
the Federal Reserve. Friedman argues that laissez - faire government policy is more desirable than government intervention in the economy. Governments should
aim for a neutral monetary policy oriented toward long - run economic growth, by gradual expansion of the money supply. He advocates the quantity theory of
money, that general prices are determined by money. Therefore, active monetary (e.g. easy credit) or fiscal (e.g. tax and spend) policy can have unintended
negative effects. In Capitalism and Freedom (1962), Friedman wrote:
</item 61>

<item 62>
Robert Smallwood
Smallwood moved to New Orleans where he worked for Burroughs Corporation (later Unisys after a merger with Sperry) implementing mainframe computer and document
management systems for commercial banks and the Federal Reserve Bank branch in New Orleans. Later he worked for Wang Laboratories where he implemented some of
the first commercially available document imaging systems, and law firm software.
</item 62>

<item 63>
Police
Colquhoun's utilitarian approach to the problem – using a cost-benefit argument to obtain support from businesses standing to benefit – allowed him to achieve
what Henry and John Fielding failed for their Bow Street detectives. Unlike the stipendiary system at Bow Street, the river police were full-time, salaried
officers prohibited from taking private fees. His other contribution was the concept of preventive policing; his police were to act as a highly visible
deterrent to crime by their permanent presence on the Thames. Colquhoun's innovations were a critical development leading up to Robert Peel's "new" police three
decades later.
</item 63>

<item 64>
Myron Orfield
Myron Orfield (born July 27, 1961) is an American law professor at the University of Minnesota, director of its Institute on Metropolitan Opportunity, and a
former non-resident senior fellow at the Brookings Institution. He has been called "the most influential social demographer in America's burgeoning regional
movement." Orfield teaches and writes in the fields of civil rights, state and local government, state and local finance, land use, questions of regional
governance, and the legislative process. He is known for developing a classification scheme for U.S. suburbs (based on stage of development, social stress and
fiscal capacity), documenting suburban racial change and resegregation, and for developing innovative regional land use, public finance, and governmental
reforms. He is a former member of the Minnesota Legislature, having served in both the state house (1991-2001) and senate (2001-2003) and is the younger brother
of Gary Orfield, a political scientist at UCLA.
</item 64>

<item 65>
Jonathan Lippman
Jonathan Lippman (born May 19, 1945) is an American jurist who served as Chief Judge of the New York Court of Appeals from 2009 through 2015. He is currently Of
Counsel in the Litigation & Trial Department of Latham & Watkins’ New York office.
</item 65>

<item 66>
Theron S. Copeland
Theron S. Copeland (July 30, 1831 – July 8, 1905) was an American law enforcement officer and police captain with the New York City Police Department. He
studied military tactics at a military academy and in the National Guard before joining the police force in 1855. Much of his career was spent as a drillmaster
and, during the New York Draft Riots in 1863, he was part of the force under Inspector Daniel C. Carpenter who confronted a mob intending to loot the New York
financial district and the United States sub-treasury. Copeland was later named in a general address to the police force for displaying ""valor and intelligent
service"" during the riots.
</item 66>

<item 67>
Hank Voight
In ``Start Digging '', Hank is offered a meritorious promotion to Lieutenant by Commander Emma Crowley (Barbara Eve Harris) and the CPD brass as part of the new
Chicago Police Superintendent's reorganization of the department that includes getting officers like him off the streets. However, before Hank could either
accept or decline the promotion, his son Justin was assaulted and later died of his injuries, causing Hank to go on a revenge mission using whatever means
necessary to find Justin's murderer. He takes the murderer to the silos, he makes him dig a hole and then kills him.
</item 67>

<item 68>
Pedrito el Drito
One of the most enduring characters in the history of Italian comics, Pedrito el Drito was created by Terenghi in 1952, making his first appearances as a naive
cowboy in the appendix to comic books "Forza John!" and "Rocky Rider". Promoted sheriff, in 1953 his stories started being regularly published on the comic
magazines "Il Monello" and "Intrepido". In the 1990s the comic series was published in "Corriere dei Piccoli" and "Lupo Alberto". In spite of its western
setting, the series was built as a humorous family saga based on the typical characters of an aggressive wife and a henpecked husband.
</item 68>

<item 69>
Royal Parker
Royal Pollokoff (April 8, 1929 – January 8, 2016), better known by the stage name Royal Parker, was an American television personality. In a broadcasting career
spanning the 1940s–1990s, he appeared in various roles, becoming a staple on television screens in the Baltimore, Maryland, area.
</item 69>

<item 70>
Joel Feinberg
Joel Feinberg (October 19, 1926 in Detroit, Michigan – March 29, 2004 in Tucson, Arizona) was an American political and legal philosopher. He is known for his
work in the fields of ethics, action theory, philosophy of law, and political philosophy as well as individual rights and the authority of the state. Feinberg
was one of the most influential figures in American jurisprudence of the last fifty years.
</item 70>

<item 71>
Friedrich Hayek
During World War II, Hayek began the ‘Abuse of Reason’ project. His goal was to show how a number of then-popular doctrines and beliefs had a common origin in
some fundamental misconceptions about the social science. In his philosophy of science, which has much in common with that of his good friend Karl Popper, Hayek
was highly critical of what he termed scientism: a false understanding of the methods of science that has been mistakenly forced upon the social sciences, but
that is contrary to the practices of genuine science. Usually, scientism involves combining the philosophers' ancient demand for demonstrative justification
with the associationists' false view that all scientific explanations are simple two-variable linear relationships.
</item 71>

<item 72>
Police
With the initial investment of £4,200, the new trial force of the Thames River Police began with about 50 men charged with policing 33,000 workers in the river
trades, of whom Colquhoun claimed 11,000 were known criminals and "on the game." The force was a success after its first year, and his men had "established
their worth by saving £122,000 worth of cargo and by the rescuing of several lives." Word of this success spread quickly, and the government passed the Marine
Police Bill on 28 July 1800, transforming it from a private to public police agency; now the oldest police force in the world. Colquhoun published a book on the
experiment, The Commerce and Policing of the River Thames. It found receptive audiences far outside London, and inspired similar forces in other cities,
notably, New York City, Dublin, and Sydney.
</item 72>

<item 73>
Karl Popper
After the Ludwig Boltzmann Gesellschaft failed to establish him as the director of a newly founded branch researching the philosophy of science, he went back
again to the United Kingdom in 1986, settling in Kenley, Surrey.
</item 73>

<item 74>
Office of National Drug Control Policy
Office of National Drug Control Policy Agency overview Formed October 27, 1986; 30 years ago (1986 - 10 - 27) Headquarters Washington, D.C., U.S. Annual budget
$31.4 billion Agency executive Richard Baum (Acting), Director Parent agency Executive Office of the President Website
usa.gov/federal-agencies/office-of-national-drug-control-policy
</item 74>

<item 75>
Tammany Hall
Tammany Hall, also known as the Society of St. Tammany, the Sons of St. Tammany, or the Columbian Order, was a New York City political organization founded in
1786 and incorporated on May 12, 1789, as the Tammany Society. It was the Democratic Party political machine that played a major role in controlling New York
City and New York State politics and helping immigrants, most notably the Irish, rise up in American politics from the 1790s to the 1960s. It typically
controlled Democratic Party nominations and political patronage in Manhattan from the mayoral victory of Fernando Wood in 1854 and used its patronage resources
to build a loyal, well - rewarded core of district and precinct leaders; after 1850 the great majority were Irish Catholics.
</item 75>

<item 76>
The Saint in New York (film)
The Saint in New York is an American 1938 crime film, directed by Ben Holmes and adapted from Leslie Charteris's novel of the same name by Charles Kaufman and
Mortimer Offner. After a police lieutenant is killed, the New York Police Department enlists gentleman criminal Simon Templar to fight criminal elements in the
city.
</item 76>

<item 77>
Vallabhbhai Patel
Vallabhbhai  Patel (31 October 1875 – 15 December 1950), popularly known as Sardar Patel, was an Indian politician. He served as the first Deputy Prime Minister
of India. He was an Indian barrister and statesman, a senior leader of the Indian National Congress and a founding father of the Republic of India who played a
leading role in the country's struggle for independence and guided its integration into a united, independent nation. In India and elsewhere, he was often
called Sardar, meaning "chief" in Hindi, Urdu, and Persian. He acted as Home Minister during the political integration of India and the Indo-Pakistani War of
1947.Patel was raised in the countryside of state of Gujarat. He was a successful lawyer. He subsequently organised peasants from Kheda, Borsad, and Bardoli in
Gujarat in non-violent civil disobedience against the British Raj, becoming one of the most influential leaders in Gujarat. He was appointed as the 49th
President of Indian National Congress, organising the party for elections in 1934 and 1937 while promoting the Quit India Movement.
</item 77>

<item 78>
Father Brown (2013 TV series)
The series is set during the early 1950s, in the fictional Cotswold village of Kembleford, where Father Brown, priest at St Mary's Catholic Church, solves
murder cases. A bumbling police inspector, who often arrests the wrong suspect, gets annoyed by Father Brown's success.
</item 78>

<item 79>
Francis J. Banfield
Francis J. Banfield (December 1827 – March 4, 1883) was an American soldier, law enforcement officer, police sergeant and founding member of the New York City
Police Department "Steamboat Squad". Born in England, he emigrated to the United States as a child. He worked as a painter in his youth and later served in the
Mexican-American War. He lived in California for a time before returning the New York to join the police force in June 1857.
</item 79>

<item 80>
A Touch of Frost
The series stars David Jason as Detective Inspector William Edward ``Jack ''Frost, an experienced and dedicated detective who frequently clashes with his
superiors. In his cases, Frost is usually assisted by a variety of different detective sergeants or constables, with each bringing a different slant to the
particular case. Comic relief is provided by Frost's interactions with the bureaucratically - minded Superintendent Norman`` Horn - rimmed Harry'' Mullett,
played by Bruce Alexander.
</item 80>

<item 81>
The Great Detective
"The Great Detective" was inspired by the exploits of John Wilson Murray, Canada's first government-appointed detective, set in the latter part of the Victorian
era. The leading character, Inspector Alistair Cameron, was a fictional counterpart of Murray. Inspector Cameron was ably assisted by his friend, forensic
scientist Dr. Chisholm. A taped series, "The Great Detective" was produced on location at Rockwood, Kleinburg and Shadow Lake in Ontario, as well as Victoria,
areas of downtown Toronto and CBC's television Studio 7.
</item 81>

<item 82>
Mart Stam
His style of design has been classified as New Objectivity, an art movement formed during the depression in 1920's Germany, as a counter-movement and an out
growth of Expressionism.
</item 82>

<item 83>
Jack London
Jack London's mother, Flora Wellman, was the fifth and youngest child of Pennsylvania Canal builder Marshall Wellman and his first wife, Eleanor Garrett Jones.
Marshall Wellman was descended from Thomas Wellman, an early Puritan settler in the Massachusetts Bay Colony. Flora left Ohio and moved to the Pacific coast
when her father remarried after her mother died. In San Francisco, Flora worked as a music teacher and spiritualist, claiming to channel the spirit of a Sauk
chief, Black Hawk.Biographer Clarice Stasz and others believe London's father was astrologer William Chaney. Flora Wellman was living with Chaney in San
Francisco when she became pregnant. Whether Wellman and Chaney were legally married is unknown. Most San Francisco civil records were destroyed by the extensive
fires that followed the 1906 earthquake; nobody knows what name appeared on her son's birth certificate.
</item 83>

<item 84>
Humanism
This early group was democratically organised, with male and female members participating in the election of the leadership and promoted knowledge of the
sciences, philosophy, and the arts. The Ethical Culture movement was founded in 1876. The movement's founder, Felix Adler, a former member of the Free Religious
Association, conceived of Ethical Culture as a new religion that would retain the ethical message at the heart of all religions. Ethical Culture was religious
in the sense of playing a defining role in people's lives and addressing issues of ultimate concern.
</item 84>

<item 85>
Robin (character)
Robin is the name of several fictional superheroes appearing in American comic books published by DC Comics. The character was originally created by Bob Kane,
Bill Finger, and Jerry Robinson, to serve as a junior counterpart to the superhero Batman. The character's first incarnation, Dick Grayson, debuted in Detective
Comics # 38 (April 1940). Conceived as a way to attract young readership, Robin garnered overwhelmingly positive critical reception, doubling the sales of the
Batman titles. The early adventures of Robin included Star Spangled Comics # 65 -- 130 (1947 -- 1952), which was the character's first solo feature. Robin made
regular appearances in Batman related comic books and other DC Comics publications from 1940 through the early 1980s until the character set aside the Robin
identity and became the independent superhero Nightwing. The team of Batman and Robin has commonly been referred to as the Caped Crusaders or Dynamic Duo.
</item 85>

<item 86>
Shark in the Park
Shark in the Park was a New Zealand television drama series. A police procedural, it revolved around the professional and private lives of a group of officers
at a Wellington police station under the command of Inspector Brian "Sharky" Finn. The title came from the informal code term used by officers to indicate that
the Inspector was about and they should "look busy".
</item 86>

<item 87>
Edward G. Robinson
After one of his brothers was attacked by an anti-semitic mob, the family decided to immigrate to the United States. Robinson arrived in New York City on
February 21, 1904. "At Ellis Island I was born again", he wrote. "Life for me began when I was 10 years old." He grew up on the Lower East Side, had his Bar
Mitzvah at First Roumanian-American Congregation, and attended Townsend Harris High School and then the City College of New York, planning to become a criminal
attorney. An interest in acting and performing in front of people led to him winning an American Academy of Dramatic Arts scholarship, after which he changed
his name to "Edward G. Robinson" (the G. standing for his original surname).
</item 87>

<item 88>
Intellectual property
The German equivalent was used with the founding of the North German Confederation whose constitution granted legislative power over the protection of
intellectual property (Schutz des geistigen Eigentums) to the confederation. When the administrative secretariats established by the Paris Convention (1883) and
the Berne Convention (1886) merged in 1893, they located in Berne, and also adopted the term intellectual property in their new combined title, the United
International Bureaux for the Protection of Intellectual Property.
</item 88>

<item 89>
The North Star (anti-slavery newspaper)
The North Star was a nineteenth - century anti-slavery newspaper published from the Talman Building in Rochester, New York by abolitionist Frederick Douglass.
The paper commenced publication on December 3, 1847 and ceased as The North Star in June 1851 when it merged with Gerrit Smith's Liberty Party Paper (based in
Syracuse, New York) to form Frederick Douglass' Paper. The North Star's slogan was ``Right is of no Sex -- Truth is of no Color -- God is the Father of us all,
and we are all Brethren. ''
</item 89>

<item 90>
Damian Wayne
Having grown up in a laboratory, Damian Wayne as a pre-adolescent is left by his mother in the care of his father, who had been unaware of his son's existence.
He is violent and self - important and was trained by the League of Assassins, learning to kill at a young age, which troubles the relationship with his father,
who refuses to kill. However, the Dark Knight does care for his lost progeny. After the events of Batman R.I.P. and Batman: Battle for the Cowl, he takes the
role of Robin at ten years of age, becoming the fifth person to use the Robin persona. He first worked with Dick Grayson before going to work alongside his
father, upon the original's return to the role of Batman. He continued to serve as Robin until 2013's Batman, Inc. # 8, in which he is killed by the Heretic, an
agent of his mother and his own artificially - aged clone. In 2014's Batman and Robin vol. 2, # 37, Batman resurrects Damian Wayne.
</item 90>

<item 91>
Redcap (TV series)
It starred John Thaw as Sergeant John Mann, a member of the Special Investigation Branch of the Royal Military Police and ran for two series and 26 episodes
between 1964 and 1966. Other actors appearing in the series included Kenneth Colley, Keith Barron, Windsor Davies, David Battley and Allan Cuthbertson. The
series was created by Jack Bell and employed a variety of writers including Roger Marshall, Troy Kennedy-Martin, Jeremy Paul, Robert Holles and Richard Harris.
</item 91>

<item 92>
William Bross Lloyd
William Bross Lloyd (February 24, 1875 – June 30, 1946) was an American attorney and political activist. The oldest son of the muckraking journalist Henry
Demarest Lloyd and Jessie Bross, daughter of "Chicago Tribune" founder William Bross, William Bross Lloyd is best remembered as a founding member and financial
angel of the fledgling Communist Labor Party of America, forerunner of the Communist Party USA.
</item 92>

<item 93>
Father Brown, Detective
Father Brown, Detective is a 1934 American mystery film directed by Edward Sedgwick and starring Walter Connolly, Paul Lukas and Gertrude Michael. It is based
on the Father Brown story "The Blue Cross" by G.K. Chesterton, a story which also informed the 1954 film "Father Brown" with Alec Guinness and Peter Finch.
</item 93>

<item 94>
Police
The word "police" was borrowed from French into the English language in the 18th century, but for a long time it applied only to French and continental European
police forces. The word, and the concept of police itself, were "disliked as a symbol of foreign oppression" (according to Britannica 1911). Before the 19th
century, the first use of the word "police" recorded in government documents in the United Kingdom was the appointment of Commissioners of Police for Scotland
in 1714 and the creation of the Marine Police in 1798.
</item 94>

<item 95>
Police
In the American Old West, policing was often of very poor quality.[citation needed] The Army often provided some policing alongside poorly resourced sheriffs
and temporarily organized posses.[citation needed] Public organizations were supplemented by private contractors, notably the Pinkerton National Detective
Agency, which was hired by individuals, businessmen, local governments and the federal government. At its height, the Pinkerton Agency's numbers exceeded those
of the United States Army.[citation needed]
</item 95>

<item 96>
Separation of powers
The term tripartite system is commonly ascribed to French Enlightenment political philosopher Baron de Montesquieu, although he did not use such a term. In
reality he referred to ``distribution ''of powers. In The Spirit of the Laws (1748), Montesquieu described the various forms of distribution of political power
among a legislature, an executive, and a judiciary. Montesquieu's approach was to present and defend a form of government which was not excessively centralized
in all its powers to a single monarch or similar ruler, form of government known then as`` aristocracy''. He based this model on the Constitution of the Roman
Republic and the British constitutional system. Montesquieu took the view that the Roman Republic had powers separated so that no one could usurp complete
power. In the British constitutional system, Montesquieu discerned a separation of powers among the monarch, Parliament, and the courts of law.
</item 96>

<item 97>
Joseph Fort Newton
He was born in Decatur, Texas, the son of a Baptist minister turned attorney. He attended Southern Baptist Seminary, and Harvard University. While at Harvard he
studied under William James. Newton held the honorary degrees of Doctor of Hebrew Literature (Coe College, 1912), Doctor of Divinity (Tufts University, 1919),
Doctor of Humane Letters (Hobart and William Smith Colleges, 1926), and Doctor of Laws (Temple University, 1929).
</item 97>

<item 98>
Alfred North Whitehead
To put it another way, a thing or person is often seen as having a "defining essence" or a "core identity" that is unchanging, and describes what the thing or
person really is. In this way of thinking, things and people are seen as fundamentally the same through time, with any changes being qualitative and secondary
to their core identity (e.g. "Mark's hair has turned gray as he has gotten older, but he is still the same person"). But in Whitehead's cosmology, the only
fundamentally existent things are discrete "occasions of experience" that overlap one another in time and space, and jointly make up the enduring person or
thing. On the other hand, what ordinary thinking often regards as "the essence of a thing" or "the identity/core of a person" is an abstract generalization of
what is regarded as that person or thing's most important or salient features across time. Identities do not define people, people define identities. Everything
changes from moment to moment, and to think of anything as having an "enduring essence" misses the fact that "all things flow", though it is often a useful way
of speaking.
</item 98>

<item 99>
Professional Father
Professional Father is an American situation comedy that aired from January to July 1955 on CBS. The series stars Stephen Dunne. It replaced "That's My Boy" in
the CBS schedule.
</item 99>

<item 100>
Karl Popper
In 1937, Popper finally managed to get a position that allowed him to emigrate to New Zealand, where he became lecturer in philosophy at Canterbury University
College of the University of New Zealand in Christchurch. It was here that he wrote his influential work The Open Society and its Enemies. In Dunedin he met the
Professor of Physiology John Carew Eccles and formed a lifelong friendship with him. In 1946, after the Second World War, he moved to the United Kingdom to
become reader in logic and scientific method at the London School of Economics. Three years later, in 1949, he was appointed professor of logic and scientific
method at the University of London. Popper was president of the Aristotelian Society from 1958 to 1959. He retired from academic life in 1969, though he
remained intellectually active for the rest of his life. In 1985, he returned to Austria so that his wife could have her relatives around her during the last
months of her life; she died in November that year.
</item 100>
=== END ITEM id=d1633cc41f10386d ===
