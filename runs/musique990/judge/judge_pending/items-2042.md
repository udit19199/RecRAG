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

=== ITEM id=c07f8f9593c90a92 ===
Gold sentences and facts:
Sentence 0: Arizona ( (listen); Navajo: Hoozdo Hahoodzo Navajo pronunciation: [xòːztò xɑ̀xòːtsò]; O'odham: Alĭ ṣonak Uto-Aztecan pronunciation: [ˡaɺi ˡʂonak]) is a state in the southwestern region of the United States. It is also part of the Western and the Mountain states. It is the sixth largest and the 14th most populous of the 50 states. Its capital and largest city is Phoenix. Arizona shares the Four Corners region with Utah, Colorado, and New Mexico; its other neighboring states are Nevada and California to the west and the Mexican states of Sonora and Baja California to the south and southwest.
  Fact 0.0: Arizona is a state in the southwestern region of the United States.
  Fact 0.1: Arizona's Navajo name is Hoozdo Hahoodzo.
  Fact 0.2: Arizona's O'odham name is Ali sonak.
  Fact 0.3: Arizona is part of the Western states.
  Fact 0.4: Arizona is part of the Mountain states.
  Fact 0.5: Arizona is the sixth largest of the 50 states.
  Fact 0.6: Arizona is the 14th most populous of the 50 states.
  Fact 0.7: Arizona's capital and largest city is Phoenix.
  Fact 0.8: Arizona shares the Four Corners region with Utah, Colorado, and New Mexico.
  Fact 0.9: Arizona's other neighboring states are Nevada and California to the west.
  Fact 0.10: Arizona's neighboring Mexican states are Sonora and Baja California to the south and southwest.
Sentence 1: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career victory for Indy legend Mario Andretti (1993).
  Fact 1.0: The race was revived after a hiatus of eleven years.
  Fact 1.1: The Verizon IndyCar Series revived the race in 2016.
  Fact 1.2: The race was held on Saturday night under the lights.
  Fact 1.3: Phoenix is considered a popular Indy car track.
  Fact 1.4: Phoenix has a rich history of open wheel races.
  Fact 1.5: Phoenix's open wheel race history includes a spectacular crash involving Johnny Rutherford in 1980.
  Fact 1.6: Phoenix's open wheel race history includes the final career victory of Indy legend Mario Andretti in 1993.
Sentence 2: Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German American, African American, and Native American.
  Fact 2.0: Charles Mingus was born in Nogales, Arizona.
  Fact 2.1: Charles Mingus's father, Charles Mingus Sr., was a sergeant in the U.S. Army.
  Fact 2.2: Charles Mingus was largely raised in the Watts area of Los Angeles.
  Fact 2.3: Charles Mingus's maternal grandfather was a Chinese British subject from Hong Kong.
  Fact 2.4: Charles Mingus's maternal grandmother was an African-American from the southern United States.
  Fact 2.5: Charles Mingus was the third great-grandson of the family's founding patriarch.
  Fact 2.6: By most accounts, the family's founding patriarch was a German immigrant.
  Fact 2.7: Charles Mingus's ancestors included German American, African American, and Native American people.
Sentence 3: Changes Two is an album by Charles Mingus. It was recorded on 27, 28, and 30 December 1974 at Atlantic Studios in New York City—the same sessions which resulted in Mingus' album "Changes One". Accordingly, Atlantic Records initially released the record. In 1993, it was issued on CD by Rhino Records.
  Fact 3.0: Changes Two is an album by Charles Mingus.
  Fact 3.1: Changes Two was recorded on 27, 28, and 30 December 1974.
  Fact 3.2: Changes Two was recorded at Atlantic Studios in New York City.
  Fact 3.3: The Changes Two recording sessions were the same sessions which resulted in Mingus' album 'Changes One'.
  Fact 3.4: Atlantic Records initially released Changes Two.
  Fact 3.5: Changes Two was issued on CD in 1993.
  Fact 3.6: Rhino Records issued Changes Two on CD in 1993.

Retrieved items:
<item 1>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 1>

<item 2>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 2>

<item 3>
Exhibition game
Various auto racing organizations hold exhibition events; these events usually award no championship points to participants, but they do offer prize money to
participants. The NASCAR Sprint Cup Series holds two exhibition events annually - the Sprint Unlimited, held at Daytona International Speedway at the start of
the season, and the NASCAR Sprint All-Star Race, held at Charlotte Motor Speedway midway through the season. Both events carry a hefty purse of over USD
$1,000,000. NASCAR has also held exhibition races at Suzuka Circuit and Twin Ring Motegi in Japan and Calder Park Thunderdome in Australia.
</item 3>

<item 4>
2018 Indianapolis 500
On a restart on 194, Oriol Servià, Stefan Wilson, and Jack Harvey were all attempting to stretch their fuel to the finish, gambling on a late caution, and a
possible surprise victory. However, with four laps to go, both Wilson and Harvey were forced to pit for fuel, as was Servià a lap later. Will Power took the
lead and cruised to victory, having led 59 laps. Polesitter Ed Carpenter led 65 laps and finished second, his best - career Indy finish. 2016 winner Alexander
Rossi had an outstanding charge from 32nd to 4th, leading one lap during the race. Power became the first driver to win both the IndyCar Grand Prix and the
Indianapolis 500, as well as the first driver to sweep both in the same year.
</item 4>

<item 5>
Desert Diamond West Valley Phoenix Grand Prix
After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a
popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career
victory for Indy legend Mario Andretti (1993).
</item 5>

<item 6>
Change of Heart (Eric Carmen album)
Change of Heart is a 1978 album by Eric Carmen. It was his third solo LP, and reached #137 on the "Billboard" album chart.
</item 6>

<item 7>
Indiana
Indiana  (listen) is a U.S. state in the Midwestern and Great Lakes regions of North America. Indiana is the 38th-largest by area and the 17th-most populous of
the 50 United States. Its capital and largest city is Indianapolis. Indiana was admitted to the United States as the 19th U.S. state on December 11, 1816.
Indiana borders Lake Michigan to the northwest, Michigan to the north, Ohio to the east, Kentucky to the south and southeast, and Illinois to the west.
</item 7>

<item 8>
Changes Two
Changes Two is an album by Charles Mingus. It was recorded on 27, 28, and 30 December 1974 at Atlantic Studios in New York City—the same sessions which resulted
in Mingus' album "Changes One". Accordingly, Atlantic Records initially released the record. In 1993, it was issued on CD by Rhino Records.
</item 8>

<item 9>
Daytona International Speedway
On January 22, 2013, the track unveiled artist depictions of a renovated speedway. On July 5, 2013, ground was broken on the project that removed backstretch
seating and completely redevelop the frontstretch seating. The renovation to the speedway was constructed by Design - Builder Barton Malow Company in
partnership with Rossetti Architects. The project, named ``Daytona Rising '', was completed in January 2016, and cost US $400 million, placing emphasis on
improving fan experience with five expanded and redesigned fan entrances (called`` injectors''), as well as wider and more comfortable seating with more
restrooms and concession stands. After the renovations were completed, the track's grandstands include 101,000 permanent seats with the ability to increase
permanent seating to 125,000. The project was finished before the start of Speedweeks in 2016.
</item 9>

<item 10>
Logan Gomez
Logan Gomez (born December 16, 1988) is an American race car driver from Crown Point, Indiana who most notably competed in the Firestone Indy Lights Series
(formerly the Indy Pro Series).
</item 10>
=== END ITEM id=c07f8f9593c90a92 ===

=== ITEM id=eb7ace360183e5eb ===
Gold sentences and facts:
Sentence 0: Though much of Enlightenment political thought was dominated by social contract theorists, both David Hume and Adam Ferguson criticized this camp. Hume's essay Of the Original Contract argues that governments derived from consent are rarely seen, and civil government is grounded in a ruler's habitual authority and force. It is precisely because of the ruler's authority over-and-against the subject, that the subject tacitly consents; Hume says that the subjects would "never imagine that their consent made him sovereign", rather the authority did so. Similarly, Ferguson did not believe citizens built the state, rather polities grew out of social development. In his 1767 An Essay on the History of Civil Society, Ferguson uses the four stages of progress, a theory that was very popular in Scotland at the time, to explain how humans advance from a hunting and gathering society to a commercial and civil society without "signing" a social contract.
  Fact 0.0: Enlightenment political thought was dominated by social contract theorists.
  Fact 0.1: David Hume criticized the social contract theorists.
  Fact 0.2: Adam Ferguson criticized the social contract theorists.
  Fact 0.3: Hume's essay 'Of the Original Contract' argues that governments derived from consent are rarely seen.
  Fact 0.4: Hume argues that civil government is grounded in a ruler's habitual authority and force.
  Fact 0.5: The subject tacitly consents because of the ruler's authority over the subject.
  Fact 0.6: Hume says the subjects would 'never imagine that their consent made him sovereign'.
  Fact 0.7: Hume says the ruler's authority, rather than consent, made the ruler sovereign.
  Fact 0.8: Ferguson did not believe citizens built the state.
  Fact 0.9: Ferguson believed polities grew out of social development.
  Fact 0.10: In his 1767 'An Essay on the History of Civil Society', Ferguson used the four stages of progress.
  Fact 0.11: The theory of the four stages of progress was very popular in Scotland at the time.
  Fact 0.12: Ferguson used the four stages to explain how humans advance from a hunting and gathering society to a commercial and civil society.
  Fact 0.13: Ferguson's explanation of this advance does not involve 'signing' a social contract.
Sentence 1: An Essay on the History of Civil Society is a book by the Scottish Enlightenment philosopher Adam Ferguson, first published in 1767. The "Essay" established Ferguson's reputation in Britain and throughout Europe.
  Fact 1.0: 'An Essay on the History of Civil Society' is a book by the Scottish Enlightenment philosopher Adam Ferguson.
  Fact 1.1: 'An Essay on the History of Civil Society' was first published in 1767.
  Fact 1.2: The 'Essay' established Ferguson's reputation in Britain and throughout Europe.

Retrieved items:
<item 1>
Empiricism
In the 12th century CE the Andalusian Muslim philosopher and novelist Abu Bakr Ibn Tufail (known as "Abubacer" or "Ebn Tophail" in the West) included the theory
of tabula rasa as a thought experiment in his Arabic philosophical novel, Hayy ibn Yaqdhan in which he depicted the development of the mind of a feral child
"from a tabula rasa to that of an adult, in complete isolation from society" on a desert island, through experience alone. The Latin translation of his
philosophical novel, entitled Philosophus Autodidactus, published by Edward Pococke the Younger in 1671, had an influence on John Locke's formulation of tabula
rasa in An Essay Concerning Human Understanding.
</item 1>

<item 2>
The Democratic Paradox
The Democratic Paradox is a collection of essays by the Belgian political theorist Chantal Mouffe, published in 2000 by Verso Books. The essays offer further
discussion of the concept of radical democracy that Mouffe explored in "Hegemony and Socialist Strategy", co-authored by Ernesto Laclau. In this collection,
Mouffe deals with the specific conflicts between the post-Marxist democratic theory that she and Laclau theorized in "Hegemony and Socialist Strategy" and the
competing democratic theories proposed by Jürgen Habermas and John Rawls. Verso's UK blog characterizes "The Democratic Paradox" as Mouffe's most accessible
review of her perspectives on radical democracy.
</item 2>

<item 3>
Friedrich Hayek
During World War II, Hayek began the ‘Abuse of Reason’ project. His goal was to show how a number of then-popular doctrines and beliefs had a common origin in
some fundamental misconceptions about the social science. In his philosophy of science, which has much in common with that of his good friend Karl Popper, Hayek
was highly critical of what he termed scientism: a false understanding of the methods of science that has been mistakenly forced upon the social sciences, but
that is contrary to the practices of genuine science. Usually, scientism involves combining the philosophers' ancient demand for demonstrative justification
with the associationists' false view that all scientific explanations are simple two-variable linear relationships.
</item 3>

<item 4>
Friedrich Hayek
For Hayek, the supposedly stark difference between authoritarianism and totalitarianism has much importance and Hayek places heavy weight on this distinction in
his defence of transitional dictatorship. For example, when Hayek visited Venezuela in May 1981, he was asked to comment on the prevalence of totalitarian
regimes in Latin America. In reply, Hayek warned against confusing "totalitarianism with authoritarianism," and said that he was unaware of "any totalitarian
governments in Latin America. The only one was Chile under Allende". For Hayek, however, the word 'totalitarian' signifies something very specific: the want to
“organize the whole of society” to attain a “definite social goal” —which is stark in contrast to “liberalism and individualism”.
</item 4>

<item 5>
Police
Michel Foucault claims that the contemporary concept of police as a paid and funded functionary of the state was developed by German and French legal scholars
and practitioners in Public administration and Statistics in the 17th and early 18th centuries, most notably with Nicolas Delamare's Traité de la Police
("Treatise on the Police"), first published in 1705. The German Polizeiwissenschaft (Science of Police) first theorized by Philipp von Hörnigk a 17th-century
Austrian Political economist and civil servant and much more famously by Johann Heinrich Gottlob Justi who produced an important theoretical work known as
Cameral science on the formulation of police. Foucault cites Magdalene Humpert author of Bibliographie der Kameralwissenschaften (1937) in which the author
makes note of a substantial bibliography was produced of over 4000 pieces of the practice of Polizeiwissenschaft however, this maybe a mistranslation of
Foucault's own work the actual source of Magdalene Humpert states over 14,000 items were produced from the 16th century dates ranging from 1520-1850.
</item 5>

<item 6>
Karl Popper
In 2004, philosopher and psychologist Michel ter Hark (Groningen, The Netherlands) published a book, called Popper, Otto Selz and the rise of evolutionary
epistemology, in which he claimed that Popper took some of his ideas from his tutor, the German psychologist Otto Selz. Selz never published his ideas, partly
because of the rise of Nazism, which forced him to quit his work in 1933, and the prohibition of referring to Selz' work. Popper, the historian of ideas and his
scholarship, is criticised in some academic quarters for his rejection of Plato, Hegel and Marx.
</item 6>

<item 7>
Friedrich Hayek
With the help of Mises, in the late 1920s Hayek founded and served as director of the Austrian Institute for Business Cycle Research, before joining the faculty
of the London School of Economics (LSE) in 1931 at the behest of Lionel Robbins. Upon his arrival in London, Hayek was quickly recognised as one of the leading
economic theorists in the world, and his development of the economics of processes in time and the co-ordination function of prices inspired the ground-breaking
work of John Hicks, Abba Lerner, and many others in the development of modern microeconomics.
</item 7>

<item 8>
An Essay on the History of Civil Society
An Essay on the History of Civil Society is a book by the Scottish Enlightenment philosopher Adam Ferguson, first published in 1767. The "Essay" established
Ferguson's reputation in Britain and throughout Europe.
</item 8>

<item 9>
The Social Contract
The Social Contract, or Of the Social Contract, or Principles of Political Law (French: Du contrat social ou Principes du droit politique; 1762) by Jean -
Jacques Rousseau, is a book in which Rousseau theorized about the best way to establish a political community in the face of the problems of commercial society,
which he had already identified in his Discourse on Inequality (1754).
</item 9>

<item 10>
Robert Royal (author)
Royal received his BA and MA from Brown University and his PhD from The Catholic University of America. He has taught at Brown University, Rhode Island College,
and The Catholic University of America. From 1980 to 1982 he was editor-in-chief of "Prospect" magazine in Princeton, New Jersey. From 1986 to 1999 he served as
vice president of the Ethics and Public Policy Center, along with president George Weigel from 1989 to 1996.
</item 10>

<item 11>
History of economic thought
Milton Friedman (1912 -- 2006) of the Chicago School of Economics is one of the most influential economists of the late 20th, century, receiving the Nobel Prize
in Economics in 1976. He is known for A Monetary History of the United States (1963), in which he argued that the Great Depression was caused by the policies of
the Federal Reserve. Friedman argues that laissez - faire government policy is more desirable than government intervention in the economy. Governments should
aim for a neutral monetary policy oriented toward long - run economic growth, by gradual expansion of the money supply. He advocates the quantity theory of
money, that general prices are determined by money. Therefore, active monetary (e.g. easy credit) or fiscal (e.g. tax and spend) policy can have unintended
negative effects. In Capitalism and Freedom (1962), Friedman wrote:
</item 11>

<item 12>
Jean Allemane
Jean Allemane (1843, Sauveterre-de-Comminges, Haute-Garonne – 1935, Herblay in Seine-et-Oise) was a French socialist politician, veteran of the Paris Commune of
1871, pioneer of syndicalism, leader of the Socialist-Revolutionary Workers' Party (POSR) and co-founder of the unified French Section of the Workers'
International (SFIO) in 1905. He was a deputy in the National Assembly of the Third French Republic.
</item 12>

<item 13>
Alfred North Whitehead
Whitehead's most complete work on education is the 1929 book The Aims of Education and Other Essays, which collected numerous essays and addresses by Whitehead
on the subject published between 1912 and 1927. The essay from which Aims of Education derived its name was delivered as an address in 1916 when Whitehead was
president of the London Branch of the Mathematical Association. In it, he cautioned against the teaching of what he called "inert ideas" – ideas that are
disconnected scraps of information, with no application to real life or culture. He opined that "education with inert ideas is not only useless: it is, above
all things, harmful."
</item 13>

<item 14>
Hong Liangji
Hong Liangji (, 1746–1809), courtesy names Junzhi (君直) and Zhicun (稚存), was a Chinese scholar, statesman, political theorist, and philosopher. He was most
famous for his critical essay to the Jiaqing Emperor, which resulted in his banishment to Yili in Xinjiang. In modern times, he is best remembered for his essay
"Zhi Ping Pian" (, "On Governance and Well-being of the Empire") on population growth and its sociopolitical consequence, in which he raised many of the same
issues that were raised by Malthus writing during the same period in England.
</item 14>

<item 15>
Police
Peel, widely regarded as the father of modern policing, was heavily influenced by the social and legal philosophy of Jeremy Bentham, who called for a strong and
centralized, but politically neutral, police force for the maintenance of social order, for the protection of people from crime and to act as a visible
deterrent to urban crime and disorder. Peel decided to standardise the police force as an official paid profession, to organise it in a civilian fashion, and to
make it answerable to the public.
</item 15>

<item 16>
Karl Popper
In 1937, Popper finally managed to get a position that allowed him to emigrate to New Zealand, where he became lecturer in philosophy at Canterbury University
College of the University of New Zealand in Christchurch. It was here that he wrote his influential work The Open Society and its Enemies. In Dunedin he met the
Professor of Physiology John Carew Eccles and formed a lifelong friendship with him. In 1946, after the Second World War, he moved to the United Kingdom to
become reader in logic and scientific method at the London School of Economics. Three years later, in 1949, he was appointed professor of logic and scientific
method at the University of London. Popper was president of the Aristotelian Society from 1958 to 1959. He retired from academic life in 1969, though he
remained intellectually active for the rest of his life. In 1985, he returned to Austria so that his wife could have her relatives around her during the last
months of her life; she died in November that year.
</item 16>

<item 17>
Age of Enlightenment
In the mid-18th century, Paris became the center of an explosion of philosophic and scientific activity challenging traditional doctrines and dogmas. The
philosophic movement was led by Voltaire and Jean-Jacques Rousseau, who argued for a society based upon reason rather than faith and Catholic doctrine, for a
new civil order based on natural law, and for science based on experiments and observation. The political philosopher Montesquieu introduced the idea of a
separation of powers in a government, a concept which was enthusiastically adopted by the authors of the United States Constitution. While the Philosophes of
the French Enlightenment were not revolutionaries, and many were members of the nobility, their ideas played an important part in undermining the legitimacy of
the Old Regime and shaping the French Revolution.
</item 17>

<item 18>
Age of Enlightenment
The first significant work that expressed scientific theory and knowledge expressly for the laity, in the vernacular, and with the entertainment of readers in
mind, was Bernard de Fontenelle's Conversations on the Plurality of Worlds (1686). The book was produced specifically for women with an interest in scientific
writing and inspired a variety of similar works. These popular works were written in a discursive style, which was laid out much more clearly for the reader
than the complicated articles, treatises, and books published by the academies and scientists. Charles Leadbetter's Astronomy (1727) was advertised as "a Work
entirely New" that would include "short and easie  [sic] Rules and Astronomical Tables." The first French introduction to Newtonianism and the Principia was
Eléments de la philosophie de Newton, published by Voltaire in 1738. Émilie du Châtelet's translation of the Principia, published after her death in 1756, also
helped to spread Newton's theories beyond scientific academies and the university.
</item 18>

<item 19>
Age of Enlightenment
Scientific academies and societies grew out of the Scientific Revolution as the creators of scientific knowledge in contrast to the scholasticism of the
university. During the Enlightenment, some societies created or retained links to universities. However, contemporary sources distinguished universities from
scientific societies by claiming that the university's utility was in the transmission of knowledge, while societies functioned to create knowledge. As the role
of universities in institutionalized science began to diminish, learned societies became the cornerstone of organized science. Official scientific societies
were chartered by the state in order to provide technical expertise. Most societies were granted permission to oversee their own publications, control the
election of new members, and the administration of the society. After 1700, a tremendous number of official academies and societies were founded in Europe, and
by 1789 there were over seventy official scientific societies. In reference to this growth, Bernard de Fontenelle coined the term "the Age of Academies" to
describe the 18th century.
</item 19>

<item 20>
E. E. Aiken
Born in Newington, Connecticut, he graduated from Yale University in 1881, where he was Phi Beta Kappa and a member of Skull and Bones. The following year he
published "The Secret Society System." While not naming Skull and Bones, he objected to the exclusiveness of societies and fraternities. He wrote: "Real
friendship is not the result of formal compacts and societies; the spiritual bond is the true one, covenants of friendship are unnecessary, compacts are made
for different ends."
</item 20>

<item 21>
This Misery of Boots
This Misery of Boots is a 1907 political tract by H. G. Wells advocating socialism. Published by the Fabian Society, "This Misery of Boots" is the expansion of
a 1905 essay with the same name. Its five chapters condemn private property in land and means of production and calls for their expropriation by the state "not
for profit, but for service."
</item 21>

<item 22>
Political philosophy
Political and economic relations were drastically influenced by these theories as the concept of the guild was subordinated to the theory of free trade, and
Roman Catholic dominance of theology was increasingly challenged by Protestant churches subordinate to each nation-state, which also (in a fashion the Roman
Catholic Church often decried angrily) preached in the vulgar or native language of each region. However, the enlightenment was an outright attack on religion,
particularly Christianity. The most outspoken critic of the church in France was François Marie Arouet de Voltaire, a representative figure of the
enlightenment. After Voltaire, religion would never be the same again in France.
</item 22>

<item 23>
Muslim world
Yet another influential philosopher who had an influence on modern philosophy was Ibn Tufail. His philosophical novel, Hayy ibn Yaqdha, translated into Latin as
Philosophus Autodidactus in 1671, developed the themes of empiricism, tabula rasa, nature versus nurture, condition of possibility, materialism, and Molyneux's
problem. European scholars and writers influenced by this novel include John Locke, Gottfried Leibniz, Melchisédech Thévenot, John Wallis, Christiaan Huygens,
George Keith, Robert Barclay, the Quakers, and Samuel Hartlib.
</item 23>

<item 24>
Constitutional Convention (United States)
Outside the Convention in Philadelphia, there was a national convening of the Society of the Cincinnati. Washington was said to be embarrassed. The 1776 ``old
republican ''delegates like Elbridge Gerry (MA) found anything military or hereditary anathema. The Presbyterian Synod of Philadelphia and New York convention
was meeting to redefine its Confession, dropping the faith requirement for civil authority to prohibit false worship. Protestant Episcopalian Washington
attended a Roman Catholic Mass and dinner. Revolution veteran Jonas Phillips, of the Mikveh Israel Synagogue, petitioned the Convention to avoid a national oath
including belief in both Old and New Testaments. Merchants of Providence, Rhode Island, petitioned for consideration, though their Assembly had not sent a
delegation.
</item 24>

<item 25>
An Essay on Criticism
An Essay on Criticism is one of the first major poems written by the English writer Alexander Pope (1688 -- 1744). It is the source of the famous quotations
``To err is human, to forgive divine ''and`` A little learning is a dang'rous thing,'' frequently misquoted as ``A little knowledge is a dang'rous thing. ''It
first appeared in 1711 after having been written in 1709, and it is clear from Pope's correspondence that many of the poem's ideas had existed in prose form
since at least 1706. Composed in heroic couplets (pairs of adjacent rhyming lines of iambic pentameter) and written in the Horatian mode of satire, it is a
verse essay primarily concerned with how writers and critics behave in the new literary commerce of Pope's contemporary age. The poem covers a range of good
criticism and advice, and represents many of the chief literary ideals of Pope's age.
</item 25>

<item 26>
Age of Enlightenment
Though much of Enlightenment political thought was dominated by social contract theorists, both David Hume and Adam Ferguson criticized this camp. Hume's essay
Of the Original Contract argues that governments derived from consent are rarely seen, and civil government is grounded in a ruler's habitual authority and
force. It is precisely because of the ruler's authority over-and-against the subject, that the subject tacitly consents; Hume says that the subjects would
"never imagine that their consent made him sovereign", rather the authority did so. Similarly, Ferguson did not believe citizens built the state, rather
polities grew out of social development. In his 1767 An Essay on the History of Civil Society, Ferguson uses the four stages of progress, a theory that was very
popular in Scotland at the time, to explain how humans advance from a hunting and gathering society to a commercial and civil society without "signing" a social
contract.
</item 26>

<item 27>
Age of Enlightenment
The "Radical Enlightenment" promoted the concept of separating church and state, an idea that often credited to English philosopher John Locke (1632–1704).
According to his principle of the social contract, Locke said that the government lacked authority in the realm of individual conscience, as this was something
rational people could not cede to the government for it or others to control. For Locke, this created a natural right in the liberty of conscience, which he
said must therefore remain protected from any government authority.
</item 27>

<item 28>
Culture
Matthew Arnold contrasted "culture" with anarchy; other Europeans, following philosophers Thomas Hobbes and Jean-Jacques Rousseau, contrasted "culture" with
"the state of nature". According to Hobbes and Rousseau, the Native Americans who were being conquered by Europeans from the 16th centuries on were living in a
state of nature; this opposition was expressed through the contrast between "civilized" and "uncivilized." According to this way of thinking, one could classify
some countries and nations as more civilized than others and some people as more cultured than others. This contrast led to Herbert Spencer's theory of Social
Darwinism and Lewis Henry Morgan's theory of cultural evolution. Just as some critics have argued that the distinction between high and low cultures is really
an expression of the conflict between European elites and non-elites, some critics have argued that the distinction between civilized and uncivilized people is
really an expression of the conflict between European colonial powers and their colonial subjects.
</item 28>

<item 29>
Friedrich Hayek
With regard to a safety net, Hayek advocated "some provision for those threatened by the extremes of indigence or starvation, be if only in the interest of
those who require protection against acts of desperation on the part of the needy." As referenced in the section on "The economic calculation problem," Hayek
wrote that "there is no reason why... the state should not help to organize a comprehensive system of social insurance." Summarizing on this topic, Wapshott
writes "[Hayek] advocated mandatory universal health care and unemployment insurance, enforced, if not directly provided, by the state." Bernard Harcourt says
that "Hayek was adamant about this." In the 1973 Law, Legislation, and Liberty, Hayek wrote:
</item 29>

<item 30>
Jacques Duchaussoy
Jacques Duchaussoy is a French author of books on religion and literature. Among his works are "Bacon, Shakespeare ou Saint-Germain" (1962), a non-fiction book
that discussed the possibility of Francis Bacon ghost writing for Shakespeare and Cervantes; "Le Bestiaire divin ou la Symbolique des animaux" (1993, ); and "La
tradition primordiale dans les religions" (1990, ). He also wrote for the magazine "Atlantis.
</item 30>

<item 31>
Fourierism
Fourierism is the systematic set of economic, political, and social beliefs first espoused by French intellectual Charles Fourier (1772–1837). Based upon a
belief in the inevitability of communal associations of people who worked and lived together as part of the human future, Fourier's committed supporters
referred to his doctrines as Associationism. Political contemporaries and subsequent scholarship has identified Fourier's set of ideas as a form of utopian
socialisma phrase which retains mild pejorative overtones.
</item 31>

<item 32>
Friedrich Hayek
Hayek had made contact with many at the U. of Chicago in the 1940s, with Hayek's The Road to Serfdom playing a seminal role in transforming how Milton Friedman
and others understood how society works. Hayek conducted a number in influential faculty seminars while at the U. of Chicago, and a number of academics worked
on research projects sympathetic to some of Hayek's own, such as Aaron Director, who was active in the Chicago School in helping to fund and establish what
became the "Law and Society" program in the University of Chicago Law School. Hayek, Frank Knight, Friedman and George Stigler worked together in forming the
Mont Pèlerin Society, an international forum for libertarian economists. Hayek and Friedman cooperated in support of the Intercollegiate Society of
Individualists, later renamed the Intercollegiate Studies Institute, an American student organisation devoted to libertarian ideas.
</item 32>

<item 33>
Separation of powers
The term ``tripartite system ''is commonly ascribed to French Enlightenment political philosopher Baron de Montesquieu, although he did not use such a term. In
reality he referred to`` distribution'' of powers. In The Spirit of the Laws (1748), Montesquieu described the various forms of distribution of political power
among a legislature, an executive, and a judiciary. Montesquieu's approach was to present and defend a form of government which was not excessively centralized
in all its powers to a single monarch or similar ruler, form of government known then as ``aristocracy ''. He based this model on the Constitution of the Roman
Republic and the British constitutional system. Montesquieu took the view that the Roman Republic had powers separated so that no one could usurp complete
power. In the British constitutional system, Montesquieu discerned a separation of powers among the monarch, Parliament, and the courts of law.
</item 33>

<item 34>
Age of Enlightenment
The target audience of natural history was French polite society, evidenced more by the specific discourse of the genre than by the generally high prices of its
works. Naturalists catered to polite society's desire for erudition – many texts had an explicit instructive purpose. However, natural history was often a
political affair. As E. C. Spary writes, the classifications used by naturalists "slipped between the natural world and the social ... to establish not only the
expertise of the naturalists over the natural, but also the dominance of the natural over the social". The idea of taste (le goût) was a social indicator: to
truly be able to categorize nature, one had to have the proper taste, an ability of discretion shared by all members of polite society. In this way natural
history spread many of the scientific developments of the time, but also provided a new source of legitimacy for the dominant class. From this basis,
naturalists could then develop their own social ideals based on their scientific works.
</item 34>

<item 35>
Friedrich Hayek
Hayek's influence on the development of economics is widely acknowledged. Hayek is the second-most frequently cited economist (after Kenneth Arrow) in the Nobel
lectures of the prize winners in economics, which is particularly striking since his own lecture was critical of the field of orthodox economics and
neo-classical modelisation. A number of Nobel Laureates in economics, such as Vernon Smith and Herbert A. Simon, recognise Hayek as the greatest modern
economist. Another Nobel winner, Paul Samuelson, believed that Hayek was worthy of his award but nevertheless claimed that "there were good historical reasons
for fading memories of Hayek within the mainstream last half of the twentieth century economist fraternity. In 1931, Hayek's Prices and Production had enjoyed
an ultra-short Byronic success. In retrospect hindsight tells us that its mumbo-jumbo about the period of production grossly misdiagnosed the macroeconomics of
the 1927–1931 (and the 1931–2007) historical scene".
</item 35>

<item 36>
Friedrich Hayek
In 1978, Hayek came into conflict with the Liberal Party leader, David Steel, who claimed that liberty was possible only with "social justice and an equitable
distribution of wealth and power, which in turn require a degree of active government intervention" and that the Conservative Party were more concerned with the
connection between liberty and private enterprise than between liberty and democracy. Hayek claimed that a limited democracy might be better than other forms of
limited government at protecting liberty but that an unlimited democracy was worse than other forms of unlimited government because "its government loses the
power even to do what it thinks right if any group on which its majority depends thinks otherwise".
</item 36>

<item 37>
Friedrich Hayek
Friedrich Hayek CH (German: [ˈfʁiːdʁɪç ˈaʊ̯ɡʊst ˈhaɪ̯ɛk]; 8 May 1899 – 23 March 1992), born in Austria-Hungary as Friedrich August von Hayek and frequently
referred to as F. A. Hayek, was an Austrian and British economist and philosopher best known for his defense of classical liberalism. Hayek shared the 1974
Nobel Memorial Prize in Economic Sciences with Gunnar Myrdal for his "pioneering work in the theory of money and economic fluctuations and ... penetrating
analysis of the interdependence of economic, social and institutional phenomena."
</item 37>

<item 38>
Edmund Burke
The most famous passage in Burke's Reflections was his description of the events of 5–6 October 1789 and the part of Marie-Antoinette in them. Burke's account
differs little from modern historians who have used primary sources. His use of flowery language to describe it, however, provoked both praise and criticism.
Philip Francis wrote to Burke saying that what he wrote of Marie-Antoinette was "pure foppery". Edward Gibbon, however, reacted differently: "I adore his
chivalry". Burke was informed by an Englishman who had talked with the Duchesse de Biron, that when Marie-Antoinette was reading the passage, she burst into
tears and took considerable time to finish reading it. Price had rejoiced that the French king had been "led in triumph" during the October Days, but to Burke
this symbolised the opposing revolutionary sentiment of the Jacobins and the natural sentiments of those who shared his own view with horror—that the ungallant
assault on Marie-Antoinette—was a cowardly attack on a defenceless woman.
</item 38>

<item 39>
Friedrich Hayek
Hayek's work on the microeconomics of the choice theoretics of investment, non-permanent goods, potential permanent resources, and economically-adapted
permanent resources mark a central dividing point between his work in areas of macroeconomics and that of almost all other economists. Hayek's work on the
macroeconomic subjects of central planning, trade cycle theory, the division of knowledge, and entrepreneurial adaptation especially, differ greatly from the
opinions of macroeconomic "Marshallian" economists in the tradition of John Maynard Keynes and the microeconomic "Walrasian" economists in the tradition of Abba
Lerner.
</item 39>

<item 40>
Karl Schiller
Karl August Fritz Schiller (24 April 1911 – 26 December 1994) was a German economist and politician of the Social Democratic Party (SPD). From 1966 to 1972, he
was Federal Minister of Economic Affairs and from 1971 to 1972 Federal Minister of Finance. He was the inventor of the "magic square", depicting Economic
equilibrium, and of the "Concerted activity" ("") to reflate the German market. He is thus seen as one of the most influential German economists beside Ludwig
Erhard.
</item 40>

<item 41>
Simon Blackburn
He retired as the professor of philosophy at the University of Cambridge in 2011, but remains a distinguished research professor of philosophy at the University
of North Carolina at Chapel Hill, teaching every fall semester. He is also a Fellow of Trinity College, Cambridge, and a member of the professoriate of New
College of the Humanities. He was previously a Fellow of Pembroke College, Oxford and has also taught full-time at the University of North Carolina as an Edna
J. Koury Professor. He is a former president of the Aristotelian Society, having served the 2009–2010 term. He was elected a Fellow of the British Academy in
2002 and a Foreign Honorary Fellow of the American Academy of Arts & Sciences in 2008.
</item 41>

<item 42>
Friedrich Hayek
Despite this comment, Samuelson spent the last 50 years of his life obsessed with the problems of capital theory identified by Hayek and Böhm-Bawerk, and
Samuelson flatly judged Hayek to have been right and his own teacher, Joseph Schumpeter, to have been wrong on the central economic question of the 20th
century, the feasibility of socialist economic planning in a production goods dominated economy.
</item 42>

<item 43>
Friedrich Hayek
Hayek's greatest intellectual debt was to Carl Menger, who pioneered an approach to social explanation similar to that developed in Britain by Bernard
Mandeville and the Scottish moral philosophers in the Scottish Enlightenment. He had a wide-reaching influence on contemporary economics, politics, philosophy,
sociology, psychology and anthropology. For example, Hayek's discussion in The Road to Serfdom (1944) about truth, falsehood and the use of language influenced
some later opponents of postmodernism.
</item 43>

<item 44>
Friedrich Hayek
From 1962 until his retirement in 1968, he was a professor at the University of Freiburg, West Germany, where he began work on his next book, Law, Legislation
and Liberty. Hayek regarded his years at Freiburg as "very fruitful". Following his retirement, Hayek spent a year as a visiting professor of philosophy at the
University of California, Los Angeles, where he continued work on Law, Legislation and Liberty, teaching a graduate seminar by the same name and another on the
philosophy of social science. Primary drafts of the book were completed by 1970, but Hayek chose to rework his drafts and finally brought the book to
publication in three volumes in 1973, 1976 and 1979.
</item 44>

<item 45>
Darko Suvin
He is best known for several major works of criticism and literary history devoted to science fiction. He was editor of "Science-Fiction Studies" (later
respelled as "Science Fiction Studies") from 1973 to 1980. After his retirement from McGill in 1999, he has lived in Lucca, Italy. He is a Fellow of the Royal
Society of Canada (Academy of Humanities and Social Sciences).
</item 45>

<item 46>
Joel Feinberg
Joel Feinberg (October 19, 1926 in Detroit, Michigan – March 29, 2004 in Tucson, Arizona) was an American political and legal philosopher. He is known for his
work in the fields of ethics, action theory, philosophy of law, and political philosophy as well as individual rights and the authority of the state. Feinberg
was one of the most influential figures in American jurisprudence of the last fifty years.
</item 46>

<item 47>
Great man theory
The great man theory is a 19th - century idea according to which history can be largely explained by the impact of great men, or heroes; highly influential
individuals who, due to either their personal charisma, intelligence, wisdom, or political skill used their power in a way that had a decisive historical
impact. The theory was popularized in the 1840s by Scottish writer Thomas Carlyle, but in 1860 Herbert Spencer formulated a counter-argument that has remained
influential throughout the 20th century to the present: Spencer said that such great men are the products of their societies, and that their actions would be
impossible without the social conditions built before their lifetimes.
</item 47>

<item 48>
Ralph de Toledano
Ralph de Toledano (1916–2007) was a 20th-century American writer in the conservative movement in the United States throughout the second half of the 20th
century. A friend of Richard Nixon, he was a journalist and editor of "Newsweek" and the "National Review", and the author of 26 books, including two novels and
a book of poetry. Besides his political contributions, he also wrote about music, particularly jazz.
</item 48>

<item 49>
Idealism
J. M. E. McTaggart of Cambridge University, argued that minds alone exist and only relate to each other through love. Space, time and material objects are
unreal. In The Unreality of Time he argued that time is an illusion because it is impossible to produce a coherent account of a sequence of events. The Nature
of Existence (1927) contained his arguments that space, time, and matter cannot possibly be real. In his Studies in Hegelian Cosmology (Cambridge, 1901, p196)
he declared that metaphysics are not relevant to social and political action. McTaggart "thought that Hegel was wrong in supposing that metaphysics could show
that the state is more than a means to the good of the individuals who compose it". For McTaggart "philosophy can give us very little, if any, guidance in
action... Why should a Hegelian citizen be surprised that his belief as to the organic nature of the Absolute does not help him in deciding how to vote? Would a
Hegelian engineer be reasonable in expecting that his belief that all matter is spirit should help him in planning a bridge?
</item 49>

<item 50>
Separation of powers
The term tripartite system is commonly ascribed to French Enlightenment political philosopher Baron de Montesquieu, although he did not use such a term. In
reality he referred to ``distribution ''of powers. In The Spirit of the Laws (1748), Montesquieu described the various forms of distribution of political power
among a legislature, an executive, and a judiciary. Montesquieu's approach was to present and defend a form of government which was not excessively centralized
in all its powers to a single monarch or similar ruler, form of government known then as`` aristocracy''. He based this model on the Constitution of the Roman
Republic and the British constitutional system. Montesquieu took the view that the Roman Republic had powers separated so that no one could usurp complete
power. In the British constitutional system, Montesquieu discerned a separation of powers among the monarch, Parliament, and the courts of law.
</item 50>
=== END ITEM id=eb7ace360183e5eb ===

=== ITEM id=f2c589b00c9a3ec1 ===
Gold sentences and facts:
Sentence 0: A facelift was designed through late 2010 and patented on 7 January 2011 under design registration number 001845801 - 0004. The facelift was unveiled at the March 2012 Geneva Motor Show with new wheels, interior colors, new head and tail lamps and new grilles. New LED running lights were introduced as well. The F Sport was introduced, with a honeycomb grille, 8 - speed automatic transmission, and a unique sporty interior. In the US, the new model uses the Lexus Enform telematics system, which includes the Safety Connect SOS system and Shazam tagging. Sales began worldwide in April 2012 for the RX 350 and RX 450h, with sales for the F - Sport variants starting in July of the same year.
  Fact 0.0: A facelift was designed through late 2010.
  Fact 0.1: The facelift was patented on 7 January 2011.
  Fact 0.2: The facelift was patented under design registration number 001845801 - 0004.
  Fact 0.3: The facelift was unveiled at the March 2012 Geneva Motor Show.
  Fact 0.4: The facelift came with new wheels, interior colors, new head and tail lamps and new grilles.
  Fact 0.5: New LED running lights were introduced with the facelift.
  Fact 0.6: The F Sport was introduced.
  Fact 0.7: The F Sport has a honeycomb grille, an 8 - speed automatic transmission, and a unique sporty interior.
  Fact 0.8: In the US, the new model uses the Lexus Enform telematics system.
  Fact 0.9: The Lexus Enform telematics system includes the Safety Connect SOS system and Shazam tagging.
  Fact 0.10: Sales of the RX 350 and RX 450h began worldwide in April 2012.
  Fact 0.11: Sales of the F - Sport variants started in July 2012.
Sentence 1: Scion is a discontinued marque of Toyota that started in 2003. It was designed as an extension of its efforts to appeal towards younger customers. The Scion brand primarily featured sports compact vehicles (primarily badge engineered from Toyota's international models), a simplified "pure price" model, and eschewed trim levels in favor of offering a single trim for each vehicle with a range of factory and aftermarket options for buyers to choose from to personalize their vehicle. The "Scion" name, meaning the descendant of a family or heir, refers both to the brand's cars and their owners. The brand first soft launched in the United States at selected Toyota dealers in the state of California in June 2003, before expanding nationwide by February 2004. In 2010, Scion expanded into Canada. In an effort to target the generation Y demographic, Scion primarily relied on guerrilla and viral marketing techniques.
  Fact 1.0: Scion is a discontinued marque of Toyota.
  Fact 1.1: Scion started in 2003.
  Fact 1.2: Scion was designed as an extension of Toyota's efforts to appeal towards younger customers.
  Fact 1.3: The Scion brand primarily featured sports compact vehicles.
  Fact 1.4: The Scion sports compact vehicles were primarily badge engineered from Toyota's international models.
  Fact 1.5: The Scion brand featured a simplified 'pure price' model.
  Fact 1.6: The Scion brand eschewed trim levels in favor of offering a single trim for each vehicle.
  Fact 1.7: The Scion brand offered a range of factory and aftermarket options for buyers to personalize their vehicle.
  Fact 1.8: The 'Scion' name means the descendant of a family or heir.
  Fact 1.9: The 'Scion' name refers both to the brand's cars and their owners.
  Fact 1.10: The Scion brand first soft launched in the United States at selected Toyota dealers in California in June 2003.
  Fact 1.11: The Scion brand expanded nationwide in the United States by February 2004.
  Fact 1.12: Scion expanded into Canada in 2010.
  Fact 1.13: To target the generation Y demographic, Scion primarily relied on guerrilla and viral marketing techniques.
Sentence 2: Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan, affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to distinguish themselves from their mass-market brands.
  Fact 2.0: Some buyers lamented the small size of the first Japanese compacts.
  Fact 2.1: Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and the Datsun 810.
  Fact 2.2: These larger cars added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking.
  Fact 2.3: These larger cars added these amenities without increasing the price of the vehicle.
  Fact 2.4: A decade after the 1973 oil crisis, Honda, Toyota and Nissan were affected by the 1981 voluntary export restraints.
  Fact 2.5: Honda, Toyota and Nissan opened US assembly plants.
  Fact 2.6: Honda, Toyota and Nissan established their luxury divisions (Acura, Lexus and Infiniti, respectively).
  Fact 2.7: The luxury divisions were established to distinguish Honda, Toyota and Nissan from their mass-market brands.

Retrieved items:
<item 1>
Scion xD
The Scion xD is a five-door subcompact hatchback marketed in the U.S. and Canada by Japanese manufacturer Toyota beginning with the 2008 model year — replacing
the xA. The Scion xD and the second generation xB were first shown to the public on February 8, 2007 at the Chicago Auto Show. The xD appeared in Scion
showrooms in mid-2007 in the USA and in 2011 for Canada. The Scion xD was discontinued in 2014, and was succeeded by the Toyota C-HR in 2017.
</item 1>

<item 2>
Acura RL
The first-generation Acura RL was a rebadged version of the third-generation Honda Legend, and was first introduced to the North American market in 1996, to
replace the second-generation Acura Legend. The second-generation Acura RL was a rebadged version of the fourth-generation Honda Legend, introduced to the North
American market in September 2004, as a 2005 model. This iteration of the RL received an extensive mid-generational facelift for the 2009 model year, and a
further update for 2011. The third-generation debuted for the 2014 model year as the Acura RLX.
</item 2>

<item 3>
Acura RL
The Acura RL is a mid-sized / executive luxury car that was manufactured by the Acura division of Honda for the 1996–2012 model years over two generations. The
RL was the flagship of the marque, having succeeded the Acura Legend, and was replaced in 2013 by the Acura RLX. All models of the Legend, RL and RLX lines have
been adapted from the Japanese domestic market Honda Legend. The model name "RL" is an abbreviation for "Refined Luxury."
</item 3>

<item 4>
Lexus RX
A facelift was designed through late 2010 and patented on 7 January 2011 under design registration number 001845801 - 0004. The facelift was unveiled at the
March 2012 Geneva Motor Show with new wheels, interior colors, new head and tail lamps and new grilles. New LED running lights were introduced as well. The F
Sport was introduced, with a honeycomb grille, 8 - speed automatic transmission, and a unique sporty interior. In the US, the new model uses the Lexus Enform
telematics system, which includes the Safety Connect SOS system and Shazam tagging. Sales began worldwide in April 2012 for the RX 350 and RX 450h, with sales
for the F - Sport variants starting in July of the same year.
</item 4>

<item 5>
Acura ZDX
The Acura ZDX is a mid-size luxury crossover SUV developed by Honda for its upmarket brand Acura. The car was originally scheduled to be called the Acura MSX.
The ZDX debuted at the 2009 New York International Auto Show on April 8, 2009. The vehicle was also the first to be completely designed at Acura's southern
California design studio in Torrance.
</item 5>

<item 6>
Acura RDX
Second generation Acura RDX 2013 Acura RDX Overview Production Mar 2012 -- present Model years 2013 -- present Assembly East Liberty, Ohio, United States East
Liberty Auto Plant Powertrain Engine 3.0 L J30Y1 V6 (China Only) 3.5 L J35Y V6 Transmission 6 - speed automatic Dimensions Wheelbase 105.7 inches (9 foot 6
inches Length 183.7 inches (16 ft 7 inches Width 73 inches (6 foot 7 inches) Height 64.2 inches (5 foot 8 inches Curb weight 3,717 lb (1,686 kg) (FWD) 3,838 lb
(1,741 kg) (AWD)
</item 6>

<item 7>
Acura MDX
The Acura MDX, or Honda MDX as known in Japan and Australia (only the first generation was imported), is a mid-size three-row luxury crossover, produced by the
Japanese automaker Honda under its Acura luxury nameplate since 2000. The alphanumeric moniker stands for "Multi-Dimensional luxury". According to Honda, the
MDX is the best-selling three-row luxury crossover of all time, with cumulative U.S. sales expected to surpass 700,000 units before the end of 2014. It has
ranked as the second-best selling luxury crossover after the Lexus RX, which offers only two rows of seats.
</item 7>

<item 8>
Acura RLX
The Acura RLX is a full-size luxury sedan manufactured by Honda and sold under their Acura division, released in 2013. Succeeding the Acura RL, the RLX offers
two versions, a front-wheel drive base model equipped with Acura's Precision All-Wheel Steer (P-AWS) four-wheel steering system, and a hybrid variant featuring
SH-AWD that serves as Acura's flagship. The JDM version, the Honda Legend, is only offered with the SH-AWD powertrain.
</item 8>

<item 9>
Scion bbX
The Scion bbX was first concept car to be revealed by Toyota for its daughter company, Scion. The concept was first shown at the New York International Auto
Show in 2003. As shown at the motor show, the bbX is very similar to the design of the Scion xB, sold for two generations from 2003 to 2015.
</item 9>

<item 10>
Nissan Rogue
Nissan Rogue 2014 S AWD Overview Production 2013 -- present Assembly Smyrna, Tennessee, United States (Nissan USA) Designer Keisuke Otsuki Body and chassis
Platform Nissan CMF platform (CMF - CD) Related Nissan Rogue Nissan Qashqai Renault Koleos Powertrain Engine Petrol 2.0 L MR20DD 143 hp (106 kW) I4 (144 hp for
X-Trail Hybrid) 2.5 L QR25DE 170 hp (126 kW) I4 Diesel 2.0 L 177 bhp (130kW) I4) 1.6 L Y9M 130 bhp (96 kW) I4 Transmission 6 - speed manual 6 - speed automatic
CVT Dimensions Wheelbase 2,705 mm (106.5 in) Length 4,641 mm (182.7 in) Width 1,820 mm (71.65 in) Height 1,709 mm (67.3 in) Chronology Predecessor Nissan
Qashqai + 2 (7 passenger models only)
</item 10>
=== END ITEM id=f2c589b00c9a3ec1 ===
