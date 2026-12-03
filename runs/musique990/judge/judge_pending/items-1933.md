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

=== ITEM id=71b5d95e961d458f ===
Gold sentences and facts:
Sentence 0: During World War II, Hayek began the ‘Abuse of Reason’ project. His goal was to show how a number of then-popular doctrines and beliefs had a common origin in some fundamental misconceptions about the social science. In his philosophy of science, which has much in common with that of his good friend Karl Popper, Hayek was highly critical of what he termed scientism: a false understanding of the methods of science that has been mistakenly forced upon the social sciences, but that is contrary to the practices of genuine science. Usually, scientism involves combining the philosophers' ancient demand for demonstrative justification with the associationists' false view that all scientific explanations are simple two-variable linear relationships.
  Fact 0.0: Hayek began the 'Abuse of Reason' project during World War II.
  Fact 0.1: Hayek's goal was to show that a number of then-popular doctrines and beliefs had a common origin in fundamental misconceptions about the social science.
  Fact 0.2: Hayek's philosophy of science has much in common with that of his good friend Karl Popper.
  Fact 0.3: Hayek was highly critical of what he termed scientism.
  Fact 0.4: Scientism is a false understanding of the methods of science.
  Fact 0.5: Scientism has been mistakenly forced upon the social sciences.
  Fact 0.6: Scientism is contrary to the practices of genuine science.
  Fact 0.7: Usually, scientism involves combining the philosophers' ancient demand for demonstrative justification with the associationists' false view.
  Fact 0.8: The associationists' false view is that all scientific explanations are simple two-variable linear relationships.
Sentence 1: When World War II started in 1939, it divided the world into two alliances—the Allies (the United Kingdom and France at first in Europe, China in Asia since 1937, followed in 1941 by the Soviet Union, the United States); and the Axis powers consisting of Germany, Italy and Japan.[nb 1] During World War II, the United States, United Kingdom, and Soviet Union controlled Allied policy and emerged as the "Big Three". The Republic of China and the Big Three were referred as a "trusteeship of the powerful"  and were recognized as the Allied "Big Four" in Declaration by United Nations in 1942. These four countries were referred as the "Four Policemen" of the Allies and considered as the primary victors of World War II. The importance of France was acknowledged by their inclusion, along with the other four, in the group of countries allotted permanent seats in the United Nations Security Council.
  Fact 1.0: When World War II started in 1939, it divided the world into two alliances.
  Fact 1.1: The Allies included the United Kingdom and France at first in Europe.
  Fact 1.2: The Allies included China in Asia since 1937.
  Fact 1.3: The Allies included the Soviet Union, joining in 1941.
  Fact 1.4: The Allies included the United States, joining in 1941.
  Fact 1.5: The Axis powers consisted of Germany, Italy and Japan.
  Fact 1.6: During World War II, the United States, United Kingdom, and Soviet Union controlled Allied policy.
  Fact 1.7: The United States, United Kingdom, and Soviet Union emerged as the 'Big Three'.
  Fact 1.8: The Republic of China and the Big Three were referred to as a 'trusteeship of the powerful'.
  Fact 1.9: The Republic of China and the Big Three were recognized as the Allied 'Big Four' in the Declaration by United Nations in 1942.
  Fact 1.10: The four countries were referred to as the 'Four Policemen' of the Allies.
  Fact 1.11: The four countries were considered the primary victors of World War II.
  Fact 1.12: France's importance was acknowledged by its inclusion, along with the other four, in the group of countries allotted permanent seats in the United Nations Security Council.

Retrieved items:
<item 1>
Allies of World War II
At the start of the war on 1 September 1939, the Allies consisted of France, Poland and the United Kingdom, as well as their dependent states, such as British
India. Within days they were joined by the independent Dominions of the British Commonwealth: Australia, Canada, New Zealand and South Africa. After the start
of the German invasion of North Europe until the Balkan Campaign, the Netherlands, Belgium, Greece, and Yugoslavia joined the Allies. After first having
cooperated with Germany in invading Poland whilst remaining neutral in the Allied - Axis conflict, the Soviet Union perforce joined the Allies in June 1941
after being invaded by Germany. The United States provided war materiel and money all along, and officially joined in December 1941 after the Japanese attack on
Pearl Harbor. China had already been in a prolonged war with Japan since the Marco Polo Bridge Incident of 1937, but officially joined the Allies in 1941.
</item 1>

<item 2>
ALARM
The Ministry of Defence received bids for a new anti-radiation missile in late 1982; British Aerospace Dynamics offered ALARM while Texas Instruments teamed
with Lucas Aerospace offered its HARM missile. Defence Secretary Michael Heseltine announced the selection of ALARM on 29 July 1983. The initial order was 750
missiles for the RAF. The selection process was controversial; the battle between the contractors was bitter, the Ministry of Defence favoured ALARM to retain
UK industrial capabilities while the Treasury favoured the cheaper and proven HARM.
</item 2>

<item 3>
Modern history
A series of international crises strained the League to its limits, the earliest being the invasion of Manchuria by Japan and the Abyssinian crisis of 1935/36
in which Italy invaded Abyssinia, one of the only free African nations at that time. The League tried to enforce economic sanctions upon Italy, but to no avail.
The incident highlighted French and British weakness, exemplified by their reluctance to alienate Italy and lose her as their ally. The limited actions taken by
the Western powers pushed Mussolini's Italy towards alliance with Hitler's Germany anyway. The Abyssinian war showed Hitler how weak the League was and
encouraged the remilitarization of the Rhineland in flagrant disregard of the Treaty of Versailles. This was the first in a series of provocative acts
culminating in the invasion of Poland in September 1939 and the beginning of the Second World War.
</item 3>

<item 4>
Modern history
In Latin America in the 1970s, leftists acquired a significant political influence which prompted the right-wing, ecclesiastical authorities and a large portion
of the individual country's upper class to support coup d'états to avoid what they perceived as a communist threat. This was further fueled by Cuban and United
States intervention which led to a political polarization. Most South American countries were in some periods ruled by military dictatorships that were
supported by the United States of America. In the 1970s, the regimes of the Southern Cone collaborated in Operation Condor killing many leftist dissidents,
including some urban guerrillas. However, by the early 1990s all countries had restored their democracies.
</item 4>

<item 5>
Samuel Estreicher
Samuel Estreicher (born 1948) is Dwight D. Opperman Professor of Law at New York University School of Law, director of its Center for Labor and Employment and
co-director of its Institute of Judicial Administration. He has published scores of articles and several books on labor law, employment law, employment
discrimination law, U.S. foreign relations law, international law, and Supreme Court decisionmaking.
</item 5>

<item 6>
Ralph de Toledano
Ralph de Toledano (1916–2007) was a 20th-century American writer in the conservative movement in the United States throughout the second half of the 20th
century. A friend of Richard Nixon, he was a journalist and editor of "Newsweek" and the "National Review", and the author of 26 books, including two novels and
a book of poetry. Besides his political contributions, he also wrote about music, particularly jazz.
</item 6>

<item 7>
Edmund Burke
The most famous passage in Burke's Reflections was his description of the events of 5–6 October 1789 and the part of Marie-Antoinette in them. Burke's account
differs little from modern historians who have used primary sources. His use of flowery language to describe it, however, provoked both praise and criticism.
Philip Francis wrote to Burke saying that what he wrote of Marie-Antoinette was "pure foppery". Edward Gibbon, however, reacted differently: "I adore his
chivalry". Burke was informed by an Englishman who had talked with the Duchesse de Biron, that when Marie-Antoinette was reading the passage, she burst into
tears and took considerable time to finish reading it. Price had rejoiced that the French king had been "led in triumph" during the October Days, but to Burke
this symbolised the opposing revolutionary sentiment of the Jacobins and the natural sentiments of those who shared his own view with horror—that the ungallant
assault on Marie-Antoinette—was a cowardly attack on a defenceless woman.
</item 7>

<item 8>
Military history of the United States during World War II
The military history of the United States in World War II covers the war against Germany, Italy, Japan and starting with the 7 December 1941 attack on Pearl
Harbor. During the first two years of World War II, the United States had maintained formal neutrality as made officially in the Quarantine Speech delivered by
U.S. President Franklin D. Roosevelt in 1937, while supplying Britain, the Soviet Union, and China with war material through the Lend - Lease Act which was
signed into law on 11 March 1941, as well as deploying the U.S. military to replace the British invasion forces in Iceland. In the Pacific Theater, there was
unofficial early U.S. combat activity such as the Flying Tigers. The U.S. economic sanctions on Japan, as part of the effort to deter Japanese military
aggression in Asia and the Pacific, was a major cause of the Japanese attack on Pearl Harbor.
</item 8>

<item 9>
Big Jim McLain
Big Jim McLain is a 1952 political thriller film starring John Wayne and James Arness as HUAC investigators hunting down communists in the post-war Hawaii
organized labor scene. Edward Ludwig directed.
</item 9>

<item 10>
Helen Epstein (HIV/AIDS journalist)
Helen Epstein (born 1961) is an American writer, molecular biologist, and independent consultant specializing in public health in developing countries. She has
conducted research on reproductive health and AIDS in Africa for such organizations as the Rockefeller Foundation, the Population Council, and Human Rights
Watch, and her articles have appeared in "The New York Review of Books", "The New York Times Magazine", "Granta Magazine", and many other publications. Her
research interests include the right to health care in developing countries and the relationship between poverty and health in industrialized countries.
</item 10>

<item 11>
Friedrich Hayek
In 1978, Hayek came into conflict with the Liberal Party leader, David Steel, who claimed that liberty was possible only with "social justice and an equitable
distribution of wealth and power, which in turn require a degree of active government intervention" and that the Conservative Party were more concerned with the
connection between liberty and private enterprise than between liberty and democracy. Hayek claimed that a limited democracy might be better than other forms of
limited government at protecting liberty but that an unlimited democracy was worse than other forms of unlimited government because "its government loses the
power even to do what it thinks right if any group on which its majority depends thinks otherwise".
</item 11>

<item 12>
Alfred North Whitehead
Whitehead's most complete work on education is the 1929 book The Aims of Education and Other Essays, which collected numerous essays and addresses by Whitehead
on the subject published between 1912 and 1927. The essay from which Aims of Education derived its name was delivered as an address in 1916 when Whitehead was
president of the London Branch of the Mathematical Association. In it, he cautioned against the teaching of what he called "inert ideas" – ideas that are
disconnected scraps of information, with no application to real life or culture. He opined that "education with inert ideas is not only useless: it is, above
all things, harmful."
</item 12>

<item 13>
Liberal Party of Australia
The UAP had been formed as a new conservative alliance in 1931, with Labor defector Joseph Lyons as its leader. The stance of Lyons and other Labor rebels
against the more radical proposals of the Labor movement to deal the Great Depression had attracted the support of prominent Australian conservatives. With
Australia still suffering the effects of the Great Depression, the newly formed party won a landslide victory at the 1931 Election, and the Lyons Government
went on to win three consecutive elections. It largely avoided Keynesian pump-priming and pursued a more conservative fiscal policy of debt reduction and
balanced budgets as a means of stewarding Australia out of the Depression. Lyons' death in 1939 saw Robert Menzies assume the Prime Ministership on the eve of
war. Menzies served as Prime Minister from 1939 to 1941 but resigned as leader of the minority World War II government amidst an unworkable parliamentary
majority. The UAP, led by Billy Hughes, disintegrated after suffering a heavy defeat in the 1943 election.
</item 13>

<item 14>
6,000 Enemies
6,000 Enemies is a 1939 American drama film directed by George B. Seitz and starring Walter Pidgeon as a successful District Attorney who is framed on charge of
bribery. Although innocent, he is sent to prison where he fights to clear his name.
</item 14>

<item 15>
Johannes Schüssler
The first edition of any of the works of Josephus consists of the fourth-century Latin translation of The Jewish War ascribed to Rufinus, and the sixth-century
translation of the Jewish Antiquities made at the behest of Cassiodorus. Printed only 14 years after Gutenberg's Bible, it is the first dated book of the
printer J. Schüssler in Augsburg.
</item 15>

<item 16>
New Deal
By 1936, the term ``liberal ''typically was used for supporters of the New Deal and`` conservative'' for its opponents. From 1934 to 1938, Roosevelt was
assisted in his endeavors by a ``pro-spender ''majority in Congress (drawn from two - party, competitive, non-machine, progressive and left party districts). In
the 1938 midterm election, Roosevelt and his liberal supporters lost control of Congress to the bipartisan conservative coalition. Many historians distinguish
between a`` First New Deal'' (1933 -- 1934) and a ``Second New Deal ''(1935 -- 1938), with the second one more liberal and more controversial.
</item 16>

<item 17>
Friedrich Hayek
Hayek had made contact with many at the U. of Chicago in the 1940s, with Hayek's The Road to Serfdom playing a seminal role in transforming how Milton Friedman
and others understood how society works. Hayek conducted a number in influential faculty seminars while at the U. of Chicago, and a number of academics worked
on research projects sympathetic to some of Hayek's own, such as Aaron Director, who was active in the Chicago School in helping to fund and establish what
became the "Law and Society" program in the University of Chicago Law School. Hayek, Frank Knight, Friedman and George Stigler worked together in forming the
Mont Pèlerin Society, an international forum for libertarian economists. Hayek and Friedman cooperated in support of the Intercollegiate Society of
Individualists, later renamed the Intercollegiate Studies Institute, an American student organisation devoted to libertarian ideas.
</item 17>

<item 18>
Ben Shuldiner
Shuldiner (b. April 19, 1977) was raised in New York, though his family moved considerably when he was a child due to his father Joseph Shuldiner's involvement
in the movement to improve public housing (Joseph Shuldiner eventually became an undersecretary of housing in the Clinton Administration). When Ben Shuldiner
attended Harvard University as an undergraduate, he became involved in labor activism and was selected to join the inaugural class of the AFL-CIO’s Union
Summer, where he worked organizing day care workers in urban Chicago. On campus, he co-founded Harvard’s Progressive Student Labor Movement to fight for living
wages for university employees and also served as a sports writer for The Harvard Crimson. In addition to his primary study of History of Science, he took
graduate-level education courses to earn his teaching credentials and graduated Magna Cum Laude in 1999.
</item 18>

<item 19>
Aurel Braun
Aurel Braun is Professor of International Relations and Political Science at the University of Toronto. He is also a senior member of the Centre for Eurasian,
Russian and East European Studies and of the Centre for International Studies, and a Fellow and Senator of Trinity College at the University of Toronto. Braun
has twice been appointed a Visiting Scholar at the Hoover Institution, Stanford University. Braun received his Ph.D. in international relations from the London
School of Economics (London, England). He is a Canadian citizen.
</item 19>

<item 20>
Modern history
The causes of World War I included many factors, including the conflicts and antagonisms of the four decades leading up to the war. The Triple Entente was the
name given to the loose alignment between the United Kingdom, France, and Russia after the signing of the Anglo-Russian Entente in 1907. The alignment of the
three powers, supplemented by various agreements with Japan, the United States, and Spain, constituted a powerful counterweight to the Triple Alliance of
Germany, Austria-Hungary, and Italy, the third having concluded an additional secret agreement with France effectively nullifying her Alliance commitments.
Militarism, alliances, imperialism, and nationalism played major roles in the conflict. The immediate origins of the war lay in the decisions taken by statesmen
and generals during the July Crisis of 1914, the spark (or casus belli) for which was the assassination of Archduke Franz Ferdinand of Austria.
</item 20>

<item 21>
Graham Higman
Higman was born in Louth, Lincolnshire and attended Sutton High School, Plymouth, winning a scholarship to Balliol College, Oxford. In 1939 he co-founded The
Invariant Society, the student mathematics society, and earned his DPhil from the University of Oxford in 1941. His thesis, "The units of group-rings", was
written under the direction of J. H. C. Whitehead.
</item 21>

<item 22>
Congress of the New Right
The Congress of the New Right (, Nowa Prawica or just KNP) is an economically libertarian, socially conservative and Eurosceptic political party in Poland. The
party was founded on 25 March 2011 by Janusz Korwin-Mikke, from the merger of the Liberty and Lawfulness (WiP) with several members of the Real Politics Union
(UPR). The former leader Korwin-Mikke was ousted from the party in 2015. The party assumed the official name Congress of the New Right on 12 May 2011.
</item 22>

<item 23>
An Essay on the History of Civil Society
An Essay on the History of Civil Society is a book by the Scottish Enlightenment philosopher Adam Ferguson, first published in 1767. The "Essay" established
Ferguson's reputation in Britain and throughout Europe.
</item 23>

<item 24>
Strategic bombing during World War II
Strategic bombing during World War II began on 1 September 1939 when Germany invaded Poland and the Luftwaffe (German Air Force) began bombing cities and the
civilian population in Poland in an indiscriminate aerial bombardment campaign. As the war continued to expand, bombing by both the Axis and the Allies
increased significantly. The RAF began bombing Germany in March 1940. In September 1940, the Luftwaffe began targeting British cities in 'The Blitz'. After the
beginning of Operation Barbarossa in June 1941, the Luftwaffe attacked Soviet cities and infrastructure. From 1942 onward, the British bombing campaign against
Germany became less restrictive and increasingly targeted industrial sites and eventually, civilian areas. When the United States began flying bombing missions
against Germany, it reinforced these efforts and controversial firebombings were carried out against Hamburg (1943), Dresden (1945), and other German cities.
</item 24>

<item 25>
Friedrich Hayek
During World War II, Hayek began the ‘Abuse of Reason’ project. His goal was to show how a number of then-popular doctrines and beliefs had a common origin in
some fundamental misconceptions about the social science. In his philosophy of science, which has much in common with that of his good friend Karl Popper, Hayek
was highly critical of what he termed scientism: a false understanding of the methods of science that has been mistakenly forced upon the social sciences, but
that is contrary to the practices of genuine science. Usually, scientism involves combining the philosophers' ancient demand for demonstrative justification
with the associationists' false view that all scientific explanations are simple two-variable linear relationships.
</item 25>

<item 26>
Humanism
Religious humanism is an integration of humanist ethical philosophy with religious rituals and beliefs that centre on human needs, interests, and abilities.
Though practitioners of religious humanism did not officially organise under the name of "humanism" until the late 19th and early 20th centuries, non-theistic
religions paired with human-centred ethical philosophy have a long history. The Cult of Reason (French: Culte de la Raison) was a religion based on deism
devised during the French Revolution by Jacques Hébert, Pierre Gaspard Chaumette and their supporters. In 1793 during the French Revolution, the cathedral Notre
Dame de Paris was turned into a "Temple to Reason" and for a time Lady Liberty replaced the Virgin Mary on several altars. In the 1850s, Auguste Comte, the
Father of Sociology, founded Positivism, a "religion of humanity". One of the earliest forerunners of contemporary chartered humanist organisations was the
Humanistic Religious Association formed in 1853 in London.
</item 26>

<item 27>
Group (mathematics)
The convergence of these various sources into a uniform theory of groups started with Camille Jordan's Traité des substitutions et des équations algébriques
(1870). Walther von Dyck (1882) introduced the idea of specifying a group by means of generators and relations, and was also the first to give an axiomatic
definition of an "abstract group", in the terminology of the time. As of the 20th century, groups gained wide recognition by the pioneering work of Ferdinand
Georg Frobenius and William Burnside, who worked on representation theory of finite groups, Richard Brauer's modular representation theory and Issai Schur's
papers. The theory of Lie groups, and more generally locally compact groups was studied by Hermann Weyl, Élie Cartan and many others. Its algebraic counterpart,
the theory of algebraic groups, was first shaped by Claude Chevalley (from the late 1930s) and later by the work of Armand Borel and Jacques Tits.
</item 27>

<item 28>
Friedrich Hayek
Hayek's greatest intellectual debt was to Carl Menger, who pioneered an approach to social explanation similar to that developed in Britain by Bernard
Mandeville and the Scottish moral philosophers in the Scottish Enlightenment. He had a wide-reaching influence on contemporary economics, politics, philosophy,
sociology, psychology and anthropology. For example, Hayek's discussion in The Road to Serfdom (1944) about truth, falsehood and the use of language influenced
some later opponents of postmodernism.
</item 28>

<item 29>
The Hairy Ape (film)
The Hairy Ape is a 1944 American drama film based upon the play of the same name by Eugene O'Neill. It was directed by Alfred Santell and adapted by Robert
Hardy Andrews and Decla Dunning. The film stars William Bendix, Susan Hayward, John Loder, Dorothy Comingore, Roman Bohnen, Tom Fadden and Alan Napier. The film
was released on July 2, 1944, by United Artists.
</item 29>

<item 30>
Francisco H. Vázquez
Francisco H. Vázquez (born June 11, 1949 in Guadalajara, Jalisco, Mexico) is a Mexican-American scholar and public intellectual. Vázquez is currently a tenured
professor of the history of ideas and director of the Hutchins Institute for Public Policy Studies and Community Action at the nationally known Hutchins School
of Liberal Studies at Sonoma State University. He is also the director of the Hutchins Institute for Public Policy Studies and Community Action. He co-authored
the prominent book "Latino/a Thought: Culture, Politics, and Society", (Rowman & Littlefield) with University of California Irvine professor Rodolfo D. Torres
in 2003. A second edition by Vázquez alone was issued on December 2008.
</item 30>

<item 31>
Muslim world
Other influential Muslim philosophers include al-Jahiz, a pioneer in evolutionary thought; Ibn al-Haytham (Alhazen), a pioneer of phenomenology and the
philosophy of science and a critic of Aristotelian natural philosophy and Aristotle's concept of place (topos); Al-Biruni, a critic of Aristotelian natural
philosophy; Ibn Tufail and Ibn al-Nafis, pioneers of the philosophical novel; Shahab al-Din Suhrawardi, founder of Illuminationist philosophy; Fakhr al-Din
al-Razi, a critic of Aristotelian logic and a pioneer of inductive logic; and Ibn Khaldun, a pioneer in the philosophy of history.
</item 31>

<item 32>
Werner Erhard and Associates
Werner Erhard and Associates, also known as WE&A or as WEA, operated as a commercial entity from February 1981 until early 1991. It replaced Erhard Seminars
Training, Inc. as the vehicle for delivering the "est" training, and offered what some people refer to as personal and professional development programs.
Initially WE&A marketed and staged the "est" training (in the form of the "est" seminars and workshops), but in 1984 the est Training was replaced by a more
modern, briefer, rigorous and philosophical program based on Werner Erhard's teachings called "The Forum".
</item 32>

<item 33>
Age of Enlightenment
In the mid-18th century, Paris became the center of an explosion of philosophic and scientific activity challenging traditional doctrines and dogmas. The
philosophic movement was led by Voltaire and Jean-Jacques Rousseau, who argued for a society based upon reason rather than faith and Catholic doctrine, for a
new civil order based on natural law, and for science based on experiments and observation. The political philosopher Montesquieu introduced the idea of a
separation of powers in a government, a concept which was enthusiastically adopted by the authors of the United States Constitution. While the Philosophes of
the French Enlightenment were not revolutionaries, and many were members of the nobility, their ideas played an important part in undermining the legitimacy of
the Old Regime and shaping the French Revolution.
</item 33>

<item 34>
Gleiwitz incident
The Gleiwitz incident was a part of a larger operation carried out by Abwehr and SS forces. Other orchestrated incidents were conducted along the Polish-German
border at the same time as the Gleiwitz attack, such as a house burning in the Polish Corridor and spurious propaganda. The project was called Operation Himmler
and comprised incidents giving the appearance of Polish aggression against Germany. German newspapers and politicians, including Adolf Hitler, had made
accusations against Polish authorities for months before the 1939 invasion of organising or tolerating violent ethnic cleansing of ethnic Germans living in
Poland. On 1 September 1939, the day following the Gleiwitz attack, Germany launched Fall Weiss (Case White) the invasion of Poland, which precipitated World
War II in Europe. Hitler cited the border incidents in a speech in the Reichstag on the same day, with three of them called very serious, as justification for
his invasion of Poland. Hitler had told his generals on 22 August, "I will provide a propagandistic casus belli. Its credibility doesn't matter. The victor will
not be asked whether he told the truth".
</item 34>

<item 35>
Friedrich Hayek
At the University of Vienna, Hayek earned doctorates in law and political science in 1921 and 1923 respectively; and he also studied philosophy, psychology, and
economics. For a short time, when the University of Vienna closed, Hayek studied in Constantin von Monakow's Institute of Brain Anatomy, where Hayek spent much
of his time staining brain cells. Hayek's time in Monakow's lab, and his deep interest in the work of Ernst Mach, inspired Hayek's first intellectual project,
eventually published as The Sensory Order (1952). It located connective learning at the physical and neurological levels, rejecting the "sense data"
associationism of the empiricists and logical positivists. Hayek presented his work to the private seminar he had created with Herbert Furth called the
Geistkreis.
</item 35>

<item 36>
Erik Neutsch
After 1960 Neutsch worked both as a journalist and as a writer of books.   In 1963 he became a member of the SED regional leadership team and in 1970/71 he
spent a year as a volunteer Political commissar with the National People's Army.
</item 36>

<item 37>
Anti-aircraft warfare
Initially sensors were optical and acoustic devices developed during the First World War and continued into the 1930s, but were quickly superseded by radar,
which in turn was supplemented by optronics in the 1980s. Command and control remained primitive until the late 1930s, when Britain created an integrated system
for ADGB that linked the ground-based air defence of the army's AA Command, although field-deployed air defence relied on less sophisticated arrangements. NATO
later called these arrangements an "air defence ground environment", defined as "the network of ground radar sites and command and control centres within a
specific theatre of operations which are used for the tactical control of air defence operations".
</item 37>

<item 38>
Events leading to the attack on Pearl Harbor
Beginning in 1938, the U.S. adopted a succession of increasingly restrictive trade restrictions with Japan. This included terminating its 1911 commercial treaty
with Japan in 1939, further tightened by the Export Control Act of 1940. These efforts failed to deter Japan from continuing its war in China, or from signing
the Tripartite Pact in 1940 with Nazi Germany and Fascist Italy, officially forming the Axis Powers.
</item 38>

<item 39>
Idealism
J. M. E. McTaggart of Cambridge University, argued that minds alone exist and only relate to each other through love. Space, time and material objects are
unreal. In The Unreality of Time he argued that time is an illusion because it is impossible to produce a coherent account of a sequence of events. The Nature
of Existence (1927) contained his arguments that space, time, and matter cannot possibly be real. In his Studies in Hegelian Cosmology (Cambridge, 1901, p196)
he declared that metaphysics are not relevant to social and political action. McTaggart "thought that Hegel was wrong in supposing that metaphysics could show
that the state is more than a means to the good of the individuals who compose it". For McTaggart "philosophy can give us very little, if any, guidance in
action... Why should a Hegelian citizen be surprised that his belief as to the organic nature of the Absolute does not help him in deciding how to vote? Would a
Hegelian engineer be reasonable in expecting that his belief that all matter is spirit should help him in planning a bridge?
</item 39>

<item 40>
The Democratic Paradox
The Democratic Paradox is a collection of essays by the Belgian political theorist Chantal Mouffe, published in 2000 by Verso Books. The essays offer further
discussion of the concept of radical democracy that Mouffe explored in "Hegemony and Socialist Strategy", co-authored by Ernesto Laclau. In this collection,
Mouffe deals with the specific conflicts between the post-Marxist democratic theory that she and Laclau theorized in "Hegemony and Socialist Strategy" and the
competing democratic theories proposed by Jürgen Habermas and John Rawls. Verso's UK blog characterizes "The Democratic Paradox" as Mouffe's most accessible
review of her perspectives on radical democracy.
</item 40>

<item 41>
Edward Cochrane McLean
Born on October 16, 1903, in Hoosick Falls, New York, McLean received an Artium Baccalaureus degree from Williams College in 1924 and a Bachelor of Laws from
Harvard Law School in 1929. While at Harvard, he served on the "Harvard Law Review" with Lee Pressman and knew Alger Hiss. (In the mid-1930s, both Pressman and
Hiss became members of the Ware Group, a Soviet underground apparatus founded by Harold Ware, succeeded by Whittaker Chambers).
</item 41>

<item 42>
Molotov–Ribbentrop Pact
When anti-German demonstrations erupted in Prague, Czechoslovakia, the Comintern ordered the Czech Communist Party to employ all of its strength to paralyze
"chauvinist elements." Moscow soon forced the Communist Parties of France and Great Britain to adopt an anti-war position. On 7 September, Stalin called Georgi
Dimitrov,[clarification needed] and the latter sketched a new Comintern line on the war. The new line—which stated that the war was unjust and imperialist—was
approved by the secretariat of the Communist International on 9 September. Thus, the various western Communist parties now had to oppose the war, and to vote
against war credits. Although the French Communists had unanimously voted in Parliament for war credits on 2 September and on 19 September declared their
"unshakeable will" to defend the country, on 27 September the Comintern formally instructed the party to condemn the war as imperialist. By 1 October the French
Communists advocated listening to German peace proposals, and Communist leader Maurice Thorez deserted from the French Army on 4 October and fled to Russia.
Other Communists also deserted from the army.
</item 42>

<item 43>
Friedrich Hayek
On his mother's side, Hayek was second cousin to the philosopher Ludwig Wittgenstein. His mother often played with Wittgenstein's sisters, and had known Ludwig
well. As a result of their family relationship, Hayek became one of the first to read Wittgenstein's Tractatus Logico-Philosophicus when the book was published
in its original German edition in 1921. Although Hayek met Wittgenstein on only a few occasions, Hayek said that Wittgenstein's philosophy and methods of
analysis had a profound influence on his own life and thought. In his later years, Hayek recalled a discussion of philosophy with Wittgenstein, when both were
officers during World War I. After Wittgenstein's death, Hayek had intended to write a biography of Wittgenstein and worked on collecting family materials; and
he later assisted biographers of Wittgenstein.
</item 43>

<item 44>
Anti-aircraft warfare
From the early 1930s eight countries developed radar, these developments were sufficiently advanced by the late 1930s for development work on sound locating
acoustic devices to be generally halted, although equipment was retained. Furthermore, in Britain the volunteer Observer Corps formed in 1925 provided a network
of observation posts to report hostile aircraft flying over Britain. Initially radar was used for airspace surveillance to detect approaching hostile aircraft.
However, the German Würzburg radar was capable of providing data suitable for controlling AA guns and the British AA No 1 Mk 1 GL radar was designed to be used
on AA gun positions.
</item 44>

<item 45>
Political party
During the 19th and 20th century, many national political parties organized themselves into international organizations along similar policy lines. Notable
examples are The Universal Party, International Workingmen's Association (also called the First International), the Socialist International (also called the
Second International), the Communist International (also called the Third International), and the Fourth International, as organizations of working class
parties, or the Liberal International (yellow), Hizb ut-Tahrir, Christian Democratic International and the International Democrat Union (blue). Organized in
Italy in 1945, the International Communist Party, since 1974 headquartered in Florence has sections in six countries.[citation needed] Worldwide green parties
have recently established the Global Greens. The Universal Party, The Socialist International, the Liberal International, and the International Democrat Union
are all based in London. Some administrations (e.g. Hong Kong) outlaw formal linkages between local and foreign political organizations, effectively outlawing
international political parties.
</item 45>

<item 46>
Humanism
This early group was democratically organised, with male and female members participating in the election of the leadership and promoted knowledge of the
sciences, philosophy, and the arts. The Ethical Culture movement was founded in 1876. The movement's founder, Felix Adler, a former member of the Free Religious
Association, conceived of Ethical Culture as a new religion that would retain the ethical message at the heart of all religions. Ethical Culture was religious
in the sense of playing a defining role in people's lives and addressing issues of ultimate concern.
</item 46>

<item 47>
Alexander Gerschenkron
Born in Odessa, then part of the Russian Empire, Gerschenkron fled the country during the Russian Civil War in 1920 to Austria, where he attended the University
of Vienna, earning a doctorate in 1928. After the Anschluss in 1938, he emigrated to the United States.
</item 47>

<item 48>
Karl Schiller
Karl August Fritz Schiller (24 April 1911 – 26 December 1994) was a German economist and politician of the Social Democratic Party (SPD). From 1966 to 1972, he
was Federal Minister of Economic Affairs and from 1971 to 1972 Federal Minister of Finance. He was the inventor of the "magic square", depicting Economic
equilibrium, and of the "Concerted activity" ("") to reflate the German market. He is thus seen as one of the most influential German economists beside Ludwig
Erhard.
</item 48>

<item 49>
Karl Popper
In 2004, philosopher and psychologist Michel ter Hark (Groningen, The Netherlands) published a book, called Popper, Otto Selz and the rise of evolutionary
epistemology, in which he claimed that Popper took some of his ideas from his tutor, the German psychologist Otto Selz. Selz never published his ideas, partly
because of the rise of Nazism, which forced him to quit his work in 1933, and the prohibition of referring to Selz' work. Popper, the historian of ideas and his
scholarship, is criticised in some academic quarters for his rejection of Plato, Hegel and Marx.
</item 49>

<item 50>
Constitutional Movement
The Constitutional Movement was a right wing political group in the United Kingdom. It was formed in 1979 by Andrew Fountaine as the National Front
Constitutional Movement, a splinter group from the National Front. Offering a more moderate alternative to the NF, the Constitutional Movement claimed to have
2000 members by 1980.
</item 50>

<item 51>
Aftermath of World War II
At the end of the war, millions of people were dead and millions homeless, the European economy had collapsed, and much of the European industrial
infrastructure had been destroyed. The Soviet Union, too, had been heavily affected. In response, in 1947, U.S. Secretary of State George Marshall devised the
``European Recovery Program '', which became known as the Marshall Plan. Under the plan, during 1948 -- 1952 the United States government allocated US $13
billion (US $139 billion in 2016 dollars) for the reconstruction of Western Europe.
</item 51>

<item 52>
A Jury of Her Peers
"A Jury of Her Peers", written in 1917, is a short story by Susan Glaspell, loosely based on the 1900 murder of John Hossack (not the famed abolitionist), which
Glaspell covered while working as a journalist for the Des Moines Daily News. It is seen as an example of early feminist literature because two female
characters are able to solve a mystery that the male characters cannot. They are aided by their knowledge of women's psychology.
</item 52>

<item 53>
Imperialism
During the 20th century, historians John Gallagher (1919–1980) and Ronald Robinson (1920–1999) constructed a framework for understanding European imperialism.
They claim that European imperialism was influential, and Europeans rejected the notion that "imperialism" required formal, legal control by one government over
another country. "In their view, historians have been mesmerized by formal empire and maps of the world with regions colored red. The bulk of British
emigration, trade, and capital went to areas outside the formal British Empire. Key to their thinking is the idea of empire 'informally if possible and formally
if necessary.'"[attribution needed] Because of the resources made available by imperialism, the world's economy grew significantly and became much more
interconnected in the decades before World War I, making the many imperial powers rich and prosperous.
</item 53>

<item 54>
Police
Michel Foucault claims that the contemporary concept of police as a paid and funded functionary of the state was developed by German and French legal scholars
and practitioners in Public administration and Statistics in the 17th and early 18th centuries, most notably with Nicolas Delamare's Traité de la Police
("Treatise on the Police"), first published in 1705. The German Polizeiwissenschaft (Science of Police) first theorized by Philipp von Hörnigk a 17th-century
Austrian Political economist and civil servant and much more famously by Johann Heinrich Gottlob Justi who produced an important theoretical work known as
Cameral science on the formulation of police. Foucault cites Magdalene Humpert author of Bibliographie der Kameralwissenschaften (1937) in which the author
makes note of a substantial bibliography was produced of over 4000 pieces of the practice of Polizeiwissenschaft however, this maybe a mistranslation of
Foucault's own work the actual source of Magdalene Humpert states over 14,000 items were produced from the 16th century dates ranging from 1520-1850.
</item 54>

<item 55>
Muslim world
Yet another influential philosopher who had an influence on modern philosophy was Ibn Tufail. His philosophical novel, Hayy ibn Yaqdha, translated into Latin as
Philosophus Autodidactus in 1671, developed the themes of empiricism, tabula rasa, nature versus nurture, condition of possibility, materialism, and Molyneux's
problem. European scholars and writers influenced by this novel include John Locke, Gottfried Leibniz, Melchisédech Thévenot, John Wallis, Christiaan Huygens,
George Keith, Robert Barclay, the Quakers, and Samuel Hartlib.
</item 55>

<item 56>
Roberto Andorno
Roberto Andorno is Associate Professor at the Faculty of Law, University of Zurich (Switzerland). He is also Research Fellow at the University's Institute of
Biomedical Ethics and Medical History. Originally from Argentina, he holds doctoral degrees in law from the Universities of Buenos Aires (1991) and Paris XII
(1994), both on topics related to the ethical and legal aspects of assisted reproductive technologies. Between 1999 and 2005 he conducted various research
projects relating to global bioethics, human dignity, and human rights at the Laval University (Quebec, Canada), and at the Universities of Göttingen and
Tübingen, in Germany.
</item 56>

<item 57>
Anti-aircraft warfare
After the Dambusters raid in 1943 an entirely new system was developed that was required to knock down any low-flying aircraft with a single hit. The first
attempt to produce such a system used a 50 mm gun, but this proved inaccurate and a new 55 mm gun replaced it. The system used a centralised control system
including both search and targeting radar, which calculated the aim point for the guns after considering windage and ballistics, and then sent electrical
commands to the guns, which used hydraulics to point themselves at high speeds. Operators simply fed the guns and selected the targets. This system, modern even
by today's standards, was in late development when the war ended.
</item 57>

<item 58>
World War II
World War II (often abbreviated to WWII or WW2), also known as the Second World War, was a global war that lasted from 1939 to 1945, although conflicts
reflecting the ideological clash between what would become the Allied and Axis blocs began earlier. The vast majority of the world's countries -- including all
of the great powers -- eventually formed two opposing military alliances: the Allies and the Axis. It was the most global war in history; it directly involved
more than 100 million people from over 30 countries. In a state of total war, the major participants threw their entire economic, industrial, and scientific
capabilities behind the war effort, blurring the distinction between civilian and military resources. World War II was the deadliest conflict in human history,
marked by 50 to 85 million fatalities, most of which were civilians in the Soviet Union and China. It included massacres, the genocide of the Holocaust,
strategic bombing, premeditated death from starvation and disease and the only use of nuclear weapons in war.
</item 58>

<item 59>
1973 oil crisis
In response to American aid to Israel, on October 16, 1973, OPEC raised the posted price of oil by 70%, to $5.11 a barrel. The following day, oil ministers
agreed to the embargo, a cut in production by five percent from September's output and to continue to cut production in five percent monthly increments until
their economic and political objectives were met. On October 19, Nixon requested Congress to appropriate $2.2 billion in emergency aid to Israel, including $1.5
billion in outright grants. George Lenczowski notes, "Military supplies did not exhaust Nixon's eagerness to prevent Israel's collapse...This [$2.2 billion]
decision triggered a collective OPEC response." Libya immediately announced it would embargo oil shipments to the United States. Saudi Arabia and the other Arab
oil-producing states joined the embargo on October 20, 1973. At their Kuwait meeting, OAPEC proclaimed the embargo that curbed exports to various countries and
blocked all oil deliveries to the US as a "principal hostile country".
</item 59>

<item 60>
Robert Royal (author)
Royal received his BA and MA from Brown University and his PhD from The Catholic University of America. He has taught at Brown University, Rhode Island College,
and The Catholic University of America. From 1980 to 1982 he was editor-in-chief of "Prospect" magazine in Princeton, New Jersey. From 1986 to 1999 he served as
vice president of the Ethics and Public Policy Center, along with president George Weigel from 1989 to 1996.
</item 60>

<item 61>
Empiricism
In the 12th century CE the Andalusian Muslim philosopher and novelist Abu Bakr Ibn Tufail (known as "Abubacer" or "Ebn Tophail" in the West) included the theory
of tabula rasa as a thought experiment in his Arabic philosophical novel, Hayy ibn Yaqdhan in which he depicted the development of the mind of a feral child
"from a tabula rasa to that of an adult, in complete isolation from society" on a desert island, through experience alone. The Latin translation of his
philosophical novel, entitled Philosophus Autodidactus, published by Edward Pococke the Younger in 1671, had an influence on John Locke's formulation of tabula
rasa in An Essay Concerning Human Understanding.
</item 61>

<item 62>
Political philosophy
Political and economic relations were drastically influenced by these theories as the concept of the guild was subordinated to the theory of free trade, and
Roman Catholic dominance of theology was increasingly challenged by Protestant churches subordinate to each nation-state, which also (in a fashion the Roman
Catholic Church often decried angrily) preached in the vulgar or native language of each region. However, the enlightenment was an outright attack on religion,
particularly Christianity. The most outspoken critic of the church in France was François Marie Arouet de Voltaire, a representative figure of the
enlightenment. After Voltaire, religion would never be the same again in France.
</item 62>

<item 63>
Fourierism
Fourierism is the systematic set of economic, political, and social beliefs first espoused by French intellectual Charles Fourier (1772–1837). Based upon a
belief in the inevitability of communal associations of people who worked and lived together as part of the human future, Fourier's committed supporters
referred to his doctrines as Associationism. Political contemporaries and subsequent scholarship has identified Fourier's set of ideas as a form of utopian
socialisma phrase which retains mild pejorative overtones.
</item 63>

<item 64>
Karl Popper
He worked in street construction for a short amount of time, but was unable to cope with the heavy labour. Continuing to attend university as a guest student,
he started an apprenticeship as cabinetmaker, which he completed as a journeyman. He was dreaming at that time of starting a daycare facility for children, for
which he assumed the ability to make furniture might be useful. After that he did voluntary service in one of psychoanalyst Alfred Adler's clinics for children.
In 1922, he did his matura by way of a second chance education and finally joined the University as an ordinary student. He completed his examination as an
elementary teacher in 1924 and started working at an after-school care club for socially endangered children. In 1925, he went to the newly founded
Pädagogisches Institut and continued studying philosophy and psychology. Around that time he started courting Josefine Anna Henninger, who later became his
wife.
</item 64>

<item 65>
This Misery of Boots
This Misery of Boots is a 1907 political tract by H. G. Wells advocating socialism. Published by the Fabian Society, "This Misery of Boots" is the expansion of
a 1905 essay with the same name. Its five chapters condemn private property in land and means of production and calls for their expropriation by the state "not
for profit, but for service."
</item 65>

<item 66>
Western Islands (publisher)
Western Islands is the publishing arm of the John Birch Society; it is located in Appleton, Wisconsin, USA, where the society has its headquarters.
</item 66>

<item 67>
History of economic thought
Milton Friedman (1912 -- 2006) of the Chicago School of Economics is one of the most influential economists of the late 20th, century, receiving the Nobel Prize
in Economics in 1976. He is known for A Monetary History of the United States (1963), in which he argued that the Great Depression was caused by the policies of
the Federal Reserve. Friedman argues that laissez - faire government policy is more desirable than government intervention in the economy. Governments should
aim for a neutral monetary policy oriented toward long - run economic growth, by gradual expansion of the money supply. He advocates the quantity theory of
money, that general prices are determined by money. Therefore, active monetary (e.g. easy credit) or fiscal (e.g. tax and spend) policy can have unintended
negative effects. In Capitalism and Freedom (1962), Friedman wrote:
</item 67>

<item 68>
Friedrich Hayek
Hayek's work on the microeconomics of the choice theoretics of investment, non-permanent goods, potential permanent resources, and economically-adapted
permanent resources mark a central dividing point between his work in areas of macroeconomics and that of almost all other economists. Hayek's work on the
macroeconomic subjects of central planning, trade cycle theory, the division of knowledge, and entrepreneurial adaptation especially, differ greatly from the
opinions of macroeconomic "Marshallian" economists in the tradition of John Maynard Keynes and the microeconomic "Walrasian" economists in the tradition of Abba
Lerner.
</item 68>

<item 69>
Albert Eichhorn
Karl Albert August Ludwig Eichhorn (1 October 1856, Garlstorf – 3 August 1926, Braunschweig) was a German Protestant theologian. He was the author of "Das
Abendmahl im Neuen Testament" and one of the founders of the history of religions school, an approach that sought to understand all religions, including
Christianity and Judaism, as socio-cultural phenomena that developed in comparable ways. His pioneering work on the role of the contemporary needs, beliefs, and
culture that shaped the New Testament reports of the Last Supper argued that this early Christian sacramental meal reflected the influence of Near Eastern
gnostic ideas.
</item 69>

<item 70>
Friedrich Hayek
For Hayek, the supposedly stark difference between authoritarianism and totalitarianism has much importance and Hayek places heavy weight on this distinction in
his defence of transitional dictatorship. For example, when Hayek visited Venezuela in May 1981, he was asked to comment on the prevalence of totalitarian
regimes in Latin America. In reply, Hayek warned against confusing "totalitarianism with authoritarianism," and said that he was unaware of "any totalitarian
governments in Latin America. The only one was Chile under Allende". For Hayek, however, the word 'totalitarian' signifies something very specific: the want to
“organize the whole of society” to attain a “definite social goal” —which is stark in contrast to “liberalism and individualism”.
</item 70>

<item 71>
Civil disobedience
Steven Barkan writes that if defendants plead not guilty, "they must decide whether their primary goal will be to win an acquittal and avoid imprisonment or a
fine, or to use the proceedings as a forum to inform the jury and the public of the political circumstances surrounding the case and their reasons for breaking
the law via civil disobedience." A technical defense may enhance the chances for acquittal but make for more boring proceedings and reduced press coverage.
During the Vietnam War era, the Chicago Eight used a political defense, while Benjamin Spock used a technical defense. In countries such as the United States
whose laws guarantee the right to a jury trial but do not excuse lawbreaking for political purposes, some civil disobedients seek jury nullification. Over the
years, this has been made more difficult by court decisions such as Sparf v. United States, which held that the judge need not inform jurors of their
nullification prerogative, and United States v. Dougherty, which held that the judge need not allow defendants to openly seek jury nullification.
</item 71>

<item 72>
Joel Feinberg
Joel Feinberg (October 19, 1926 in Detroit, Michigan – March 29, 2004 in Tucson, Arizona) was an American political and legal philosopher. He is known for his
work in the fields of ethics, action theory, philosophy of law, and political philosophy as well as individual rights and the authority of the state. Feinberg
was one of the most influential figures in American jurisprudence of the last fifty years.
</item 72>

<item 73>
Friedrich Hayek
Hayek's influence on the development of economics is widely acknowledged. Hayek is the second-most frequently cited economist (after Kenneth Arrow) in the Nobel
lectures of the prize winners in economics, which is particularly striking since his own lecture was critical of the field of orthodox economics and
neo-classical modelisation. A number of Nobel Laureates in economics, such as Vernon Smith and Herbert A. Simon, recognise Hayek as the greatest modern
economist. Another Nobel winner, Paul Samuelson, believed that Hayek was worthy of his award but nevertheless claimed that "there were good historical reasons
for fading memories of Hayek within the mainstream last half of the twentieth century economist fraternity. In 1931, Hayek's Prices and Production had enjoyed
an ultra-short Byronic success. In retrospect hindsight tells us that its mumbo-jumbo about the period of production grossly misdiagnosed the macroeconomics of
the 1927–1931 (and the 1931–2007) historical scene".
</item 73>

<item 74>
Friedrich Hayek
From 1962 until his retirement in 1968, he was a professor at the University of Freiburg, West Germany, where he began work on his next book, Law, Legislation
and Liberty. Hayek regarded his years at Freiburg as "very fruitful". Following his retirement, Hayek spent a year as a visiting professor of philosophy at the
University of California, Los Angeles, where he continued work on Law, Legislation and Liberty, teaching a graduate seminar by the same name and another on the
philosophy of social science. Primary drafts of the book were completed by 1970, but Hayek chose to rework his drafts and finally brought the book to
publication in three volumes in 1973, 1976 and 1979.
</item 74>

<item 75>
Anti-aircraft warfare
The allies' most advanced technologies were showcased by the anti-aircraft defence against the German V-1 cruise missiles (V stands for Vergeltungswaffe,
"retaliation weapon"). The 419th and 601st Antiaircraft Gun Battalions of the US Army were first allocated to the Folkestone-Dover coast to defend London, and
then moved to Belgium to become part of the "Antwerp X" project. With the liberation of Antwerp, the port city immediately became the highest priority target,
and received the largest number of V-1 and V-2 missiles of any city. The smallest tactical unit of the operation was a gun battery consisting of four 90 mm guns
firing shells equipped with a radio proximity fuse. Incoming targets were acquired and automatically tracked by SCR-584 radar, developed at the MIT Rad Lab.
Output from the gun-laying radar was fed to the M-9 director, an electronic analog computer developed at Bell Laboratories to calculate the lead and elevation
corrections for the guns. With the help of these three technologies, close to 90% of the V-1 missiles, on track to the defence zone around the port, were
destroyed.
</item 75>

<item 76>
John Kerry
After returning to the United States, Kerry joined the Vietnam Veterans Against the War (VVAW). Then numbering about 20,000, VVAW was considered by some
(including the administration of President Richard Nixon) to be an effective, if controversial, component of the antiwar movement. Kerry participated in the
"Winter Soldier Investigation" conducted by VVAW of U.S. atrocities in Vietnam, and he appears in a film by that name that documents the investigation.
According to Nixon Secretary of Defense Melvin Laird, "I didn't approve of what he did, but I understood the protesters quite well", and he declined two
requests from the Navy to court martial Reserve Lieutenant Kerry over his antiwar activity.
</item 76>

<item 77>
Iraq War
The Iraq War was a protracted armed conflict that began in 2003 with the invasion of Iraq by a United States - led coalition that overthrew the government of
Saddam Hussein. The conflict continued for much of the next decade as an insurgency emerged to oppose the occupying forces and the post-invasion Iraqi
government. An estimated 151,000 to 600,000 or more Iraqis were killed in the first 3 -- 4 years of conflict. The U.S. became re-involved in 2014 at the head of
a new coalition; the insurgency and many dimensions of the civil armed conflict continue. The invasion occurred as part of a declared war against international
terrorism and its sponsors under the administration of U.S. President George W. Bush following the September 11 terrorist attacks.
</item 77>

<item 78>
Great power
When World War II started in 1939, it divided the world into two alliances—the Allies (the United Kingdom and France at first in Europe, China in Asia since
1937, followed in 1941 by the Soviet Union, the United States); and the Axis powers consisting of Germany, Italy and Japan.[nb 1] During World War II, the
United States, United Kingdom, and Soviet Union controlled Allied policy and emerged as the "Big Three". The Republic of China and the Big Three were referred
as a "trusteeship of the powerful"  and were recognized as the Allied "Big Four" in Declaration by United Nations in 1942. These four countries were referred as
the "Four Policemen" of the Allies and considered as the primary victors of World War II. The importance of France was acknowledged by their inclusion, along
with the other four, in the group of countries allotted permanent seats in the United Nations Security Council.
</item 78>

<item 79>
Dwight D. Eisenhower
As the 1954 congressional elections approached, and it became evident that the Republicans were in danger of losing their thin majority in both houses,
Eisenhower was among those blaming the Old Guard for the losses, and took up the charge to stop suspected efforts by the right wing to take control of the GOP.
Eisenhower then articulated his position as a moderate, progressive Republican: "I have just one purpose ... and that is to build up a strong progressive
Republican Party in this country. If the right wing wants a fight, they are going to get it ... before I end up, either this Republican Party will reflect
progressivism or I won't be with them anymore."
</item 79>

<item 80>
Dwight B. Heath
Dwight B. Heath (born November 19, 1930) is Research Professor of Anthropology at Brown University in Providence, Rhode Island. He has published extensively in
many areas of anthropology, especially on the subject of alcohol drinking patterns and their relationship to culture. Heath earned his Ph.D. from Yale in 1959,
as well as his undergraduate degree from Harvard. Heath has critiqued the viability of neo-prohibitionism as an effective approach to reducing alcohol abuse and
consults on a diversity of issues with governments and scientific organizations around the world.
</item 80>

<item 81>
Franco-Prussian War
While the republican government was amenable to war reparations or ceding colonial territories in Africa or in South East Asia to Prussia, Favre on behalf of
the Government of National Defense, declared on 6 September that France would not "yield an inch of its territory nor a stone of its fortresses." The republic
then renewed the declaration of war, called for recruits in all parts of the country and pledged to drive the German troops out of France by a guerre à
outrance. Under these circumstances, the Germans had to continue the war, yet could not pin down any proper military opposition in their vicinity. As the bulk
of the remaining French armies were digging-in near Paris, the German leaders decided to put pressure upon the enemy by attacking Paris. By September 15, German
troops reached the outskirts of the fortified city. On September 19, the Germans surrounded it and erected a blockade, as already established at Metz.
</item 81>

<item 82>
Karl Popper
In 1937, Popper finally managed to get a position that allowed him to emigrate to New Zealand, where he became lecturer in philosophy at Canterbury University
College of the University of New Zealand in Christchurch. It was here that he wrote his influential work The Open Society and its Enemies. In Dunedin he met the
Professor of Physiology John Carew Eccles and formed a lifelong friendship with him. In 1946, after the Second World War, he moved to the United Kingdom to
become reader in logic and scientific method at the London School of Economics. Three years later, in 1949, he was appointed professor of logic and scientific
method at the University of London. Popper was president of the Aristotelian Society from 1958 to 1959. He retired from academic life in 1969, though he
remained intellectually active for the rest of his life. In 1985, he returned to Austria so that his wife could have her relatives around her during the last
months of her life; she died in November that year.
</item 82>

<item 83>
In Dubious Battle
In Dubious Battle is a novel by John Steinbeck, written in 1936. The central figure of the story is an activist attempting to organize abused laborers in order
to gain fair wages and working conditions.
</item 83>

<item 84>
Alfred North Whitehead
Whitehead has had some influence on philosophy of business administration and organizational theory. This has led in part to a focus on identifying and
investigating the effect of temporal events (as opposed to static things) within organizations through an “organization studies” discourse that accommodates a
variety of 'weak' and 'strong' process perspectives from a number of philosophers. One of the leading figures having an explicitly Whiteheadian and
panexperientialist stance towards management is Mark Dibben, who works in what he calls "applied process thought" to articulate a philosophy of management and
business administration as part of a wider examination of the social sciences through the lens of process metaphysics. For Dibben, this allows "a comprehensive
exploration of life as perpetually active experiencing, as opposed to occasional – and thoroughly passive – happening." Dibben has published two books on
applied process thought, Applied Process Thought I: Initial Explorations in Theory and Research (2008), and Applied Process Thought II: Following a Trail Ablaze
(2009), as well as other papers in this vein in the fields of philosophy of management and business ethics.
</item 84>

<item 85>
Modern history
The Soviet Union created the Eastern Bloc of countries that it occupied, annexing some as Soviet Socialist Republics and maintaining others as satellite states
that would later form the Warsaw Pact. The United States and various western European countries began a policy of "containment" of communism and forged myriad
alliances to this end, including NATO. Several of these western countries also coordinated efforts regarding the rebuilding of western Europe, including western
Germany, which the Soviets opposed. In other regions of the world, such as Latin America and Southeast Asia, the Soviet Union fostered communist revolutionary
movements, which the United States and many of its allies opposed and, in some cases, attempted to "roll back". Many countries were prompted to align themselves
with the nations that would later form either NATO or the Warsaw Pact, though other movements would also emerge.
</item 85>

<item 86>
Friedrich Hayek
Friedrich Hayek CH (German: [ˈfʁiːdʁɪç ˈaʊ̯ɡʊst ˈhaɪ̯ɛk]; 8 May 1899 – 23 March 1992), born in Austria-Hungary as Friedrich August von Hayek and frequently
referred to as F. A. Hayek, was an Austrian and British economist and philosopher best known for his defense of classical liberalism. Hayek shared the 1974
Nobel Memorial Prize in Economic Sciences with Gunnar Myrdal for his "pioneering work in the theory of money and economic fluctuations and ... penetrating
analysis of the interdependence of economic, social and institutional phenomena."
</item 86>

<item 87>
Karl Popper
After the Ludwig Boltzmann Gesellschaft failed to establish him as the director of a newly founded branch researching the philosophy of science, he went back
again to the United Kingdom in 1986, settling in Kenley, Surrey.
</item 87>

<item 88>
Friedrich Hayek
Despite this comment, Samuelson spent the last 50 years of his life obsessed with the problems of capital theory identified by Hayek and Böhm-Bawerk, and
Samuelson flatly judged Hayek to have been right and his own teacher, Joseph Schumpeter, to have been wrong on the central economic question of the 20th
century, the feasibility of socialist economic planning in a production goods dominated economy.
</item 88>

<item 89>
Mohammad Zubair Khan
Dr. Mohammad Zubair Khan has a doctorate in political economy from Johns Hopkins University. After working briefly for the World Bank, he worked at the
International Monetary Fund from 1981 to 1992, assigned to a wide range of countries, including industrial countries in northern Europe and Turkey, developing
countries in south Asia, the oil producing countries in the Middle East and countries in the South Pacific region.
</item 89>

<item 90>
Treaty of Versailles
After the Versailles conference, Democratic President Woodrow Wilson claimed that ``at last the world knows America as the savior of the world! ''However, the
Republican Party, led by Henry Cabot Lodge, controlled the US Senate after the election of 1918, and the senators were divided into multiple positions on the
Versailles question. It proved possible to build a majority coalition, but impossible to build a two - thirds coalition that was needed to pass a treaty.
</item 90>

<item 91>
Konrad Adenauer
Konrad Hermann Joseph Adenauer (German: (ˈkɔnʁaːt ˈhɛɐ̯man ˈjoːzəf ˈaːdəˌnaʊ̯ɐ) (listen); 5 January 1876 -- 19 April 1967) was a German statesman who served as
the first Chancellor of the Federal Republic of Germany (West Germany) from 1949 to 1963. He led his country from the ruins of World War II to a productive and
prosperous nation that forged close relations with France, the United Kingdom and the United States. During his years in power West Germany achieved democracy,
stability, international respect and economic prosperity (``Wirtschaftswunder '', German for`` economic miracle''). He was the first leader of the Christian
Democratic Union (CDU), a Christian Democratic party that under his leadership became one of the most influential parties in the country.
</item 91>

<item 92>
Greece
Greece was eventually occupied by the Nazis who proceeded to administer Athens and Thessaloniki, while other regions of the country were given to Nazi Germany's
partners, Fascist Italy and Bulgaria. The occupation brought about terrible hardships for the Greek civilian population. Over 100,000 civilians died of
starvation during the winter of 1941–1942, tens of thousands more died because of reprisals by Nazis and collaborators, the country's economy was ruined and the
great majority of Greek Jews were deported and murdered in Nazi concentration camps. The Greek Resistance, one of the most effective resistance movements in
Europe fought vehemently against the Nazis and their collaborators. The German occupiers committed numerous atrocities, mass executions, and wholesale slaughter
of civilians and destruction of towns and villages in reprisals. In the course of the concerted anti-guerrilla campaign, hundreds of villages were
systematically torched and almost 1,000,000 Greeks left homeless. In total, the Germans executed some 21,000 Greeks, the Bulgarians 40,000 and the Italians
9,000.
</item 92>

<item 93>
Vilhelm Aubert
Vilhelm Aubert was born in Kristiania in 1922. He was the older brother of mathematician Karl Egil Aubert, born 1924. Vilhelm Aubert enrolled at the University
of Oslo in 1940, the same year as Norway was invaded by Germany as a part of the Second World War. Aubert became a member of the illegal intelligence
organization XU.
</item 93>

<item 94>
History of Germany (1945–1990)
The intended governing body of Germany was called the Allied Control Council. The commanders - in - chief exercised supreme authority in their respective zones
and acted in concert on questions affecting the whole country. Berlin, which lay in the Soviet (eastern) sector, was also divided into four sectors with the
Western sectors later becoming West Berlin and the Soviet sector becoming East Berlin, capital of East Germany.
</item 94>

<item 95>
Quit India Movement
Many Indian businessmen profiting from heavy wartime spending did not support the Quit India Movement. Many students paid more attention to Subhas Chandra Bose,
who was in exile and supporting the Axis Powers. The only outside support came from the Americans, as President Franklin D. Roosevelt pressured Prime Minister
Winston Churchill to give in to some of the Indian demands. The Quit India campaign was effectively crushed. The British refused to grant immediate
independence, saying it could happen only after the war had ended.
</item 95>

<item 96>
Friedrich Hayek
With regard to a safety net, Hayek advocated "some provision for those threatened by the extremes of indigence or starvation, be if only in the interest of
those who require protection against acts of desperation on the part of the needy." As referenced in the section on "The economic calculation problem," Hayek
wrote that "there is no reason why... the state should not help to organize a comprehensive system of social insurance." Summarizing on this topic, Wapshott
writes "[Hayek] advocated mandatory universal health care and unemployment insurance, enforced, if not directly provided, by the state." Bernard Harcourt says
that "Hayek was adamant about this." In the 1973 Law, Legislation, and Liberty, Hayek wrote:
</item 96>

<item 97>
Friedrich Hayek
During Hayek's years at the University of Vienna, Carl Menger's work on the explanatory strategy of social science and Friedrich von Wieser's commanding
presence in the classroom left a lasting influence on him. Upon the completion of his examinations, Hayek was hired by Ludwig von Mises on the recommendation of
Wieser as a specialist for the Austrian government working on the legal and economic details of the Treaty of Saint Germain. Between 1923 and 1924 Hayek worked
as a research assistant to Prof. Jeremiah Jenks of New York University, compiling macroeconomic data on the American economy and the operations of the US
Federal Reserve.
</item 97>

<item 98>
Friedrich Hayek
With the help of Mises, in the late 1920s Hayek founded and served as director of the Austrian Institute for Business Cycle Research, before joining the faculty
of the London School of Economics (LSE) in 1931 at the behest of Lionel Robbins. Upon his arrival in London, Hayek was quickly recognised as one of the leading
economic theorists in the world, and his development of the economics of processes in time and the co-ordination function of prices inspired the ground-breaking
work of John Hicks, Abba Lerner, and many others in the development of modern microeconomics.
</item 98>

<item 99>
Friedrich Hayek
Hayek's principal investigations in economics concerned capital, money, and the business cycle. Mises had earlier applied the concept of marginal utility to the
value of money in his Theory of Money and Credit (1912), in which he also proposed an explanation for "industrial fluctuations" based on the ideas of the old
British Currency School and of Swedish economist Knut Wicksell. Hayek used this body of work as a starting point for his own interpretation of the business
cycle, elaborating what later became known as the "Austrian Theory of the Business Cycle". Hayek spelled out the Austrian approach in more detail in his book,
published in 1929, an English translation of which appeared in 1933 as Monetary Theory and the Trade Cycle. There he argued for a monetary approach to the
origins of the cycle. In his Prices and Production (1931), Hayek argued that the business cycle resulted from the central bank's inflationary credit expansion
and its transmission over time, leading to a capital misallocation caused by the artificially low interest rates. Hayek claimed that "the past instability of
the market economy is the consequence of the exclusion of the most important regulator of the market mechanism, money, from itself being regulated by the market
process".
</item 99>

<item 100>
Age of Enlightenment
Though much of Enlightenment political thought was dominated by social contract theorists, both David Hume and Adam Ferguson criticized this camp. Hume's essay
Of the Original Contract argues that governments derived from consent are rarely seen, and civil government is grounded in a ruler's habitual authority and
force. It is precisely because of the ruler's authority over-and-against the subject, that the subject tacitly consents; Hume says that the subjects would
"never imagine that their consent made him sovereign", rather the authority did so. Similarly, Ferguson did not believe citizens built the state, rather
polities grew out of social development. In his 1767 An Essay on the History of Civil Society, Ferguson uses the four stages of progress, a theory that was very
popular in Scotland at the time, to explain how humans advance from a hunting and gathering society to a commercial and civil society without "signing" a social
contract.
</item 100>
=== END ITEM id=71b5d95e961d458f ===
