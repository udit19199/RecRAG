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

=== ITEM id=3fa8b9942c98ab59 ===
Gold sentences and facts:
Sentence 0: Bernd Hüttemann (born December 8, 1970 in Paderborn) is Vice President of the European Movement International and Secretary General of the European Movement Germany.
  Fact 0.0: Bernd Hüttemann was born on December 8, 1970 in Paderborn.
  Fact 0.1: Bernd Hüttemann is Vice President of the European Movement International.
  Fact 0.2: Bernd Hüttemann is Secretary General of the European Movement Germany.
Sentence 1: The European Movement International is a lobbying association that coordinates the efforts of associations and national councils with the goal of promoting European integration, and disseminating information about it.
  Fact 1.0: The European Movement International is a lobbying association.
  Fact 1.1: The European Movement International coordinates the efforts of associations and national councils.
  Fact 1.2: The European Movement International has the goal of promoting European integration.
  Fact 1.3: The European Movement International disseminates information about European integration.

Retrieved items:
<item 1>
East Germany–West Germany football rivalry
On national team level West Germany played its first post-war international on 22 November 1950 against Switzerland in Stuttgart, while East Germany played
their first game against Poland on 21 September 1952 in Warsaw and its 293rd and last on 12 September 1990 against Belgium in Brussels. The two sides met just
once on senior national team level, on 22 June 1974, in a group game of the 1974 FIFA World Cup, held in West Germany. The game in Hamburg, in front of 62,000,
was won 1 -- 0 by the guest team courtesy to a goal by Jürgen Sparwasser. East Germany finished the tournament in sixth place while West Germany won the FIFA
World Cup. For the East it was the only participation while the West won the 1954 and 1990 editions as well. The two countries never met again at this level
despite West Germany frequently requesting a rematch but the East declining, despite strong interest from East German players, coaches and fans.
</item 1>

<item 2>
Marshall Plan
The Marshall Plan (officially the European Recovery Program, ERP) was an American initiative to aid Western Europe, in which the United States gave over $12
billion (nearly $100 billion in 2016 US dollars) in economic assistance to help rebuild Western European economies after the end of World War II. The plan was
in operation for four years beginning on April 3, 1948. The goals of the United States were to rebuild war - torn regions, remove trade barriers, modernize
industry, improve European prosperity, and prevent the spread of Communism. The Marshall Plan required a lessening of interstate barriers, a dropping of many
regulations, and encouraged an increase in productivity, trade union membership, as well as the adoption of modern business procedures.
</item 2>

<item 3>
States of Germany
Federalism has a long tradition in German history. The Holy Roman Empire comprised many petty states numbering more than 300 around 1796. The number of
territories was greatly reduced during the Napoleonic Wars (1796–1814). After the Congress of Vienna (1815), 39 states formed the German Confederation. The
Confederation was dissolved after the Austro-Prussian War and replaced by a North German Federation under Prussian hegemony; this war left Prussia dominant in
Germany, and German nationalism would compel the remaining independent states to ally with Prussia in the Franco-Prussian War of 1870–71, and then to accede to
the crowning of King Wilhelm of Prussia as German Emperor. The new German Empire included 25 states (three of them, Hanseatic cities) and the imperial territory
of Alsace-Lorraine. The empire was dominated by Prussia, which controlled 65% of the territory and 62% of the population. After the territorial losses of the
Treaty of Versailles, the remaining states continued as republics of a new German federation.
</item 3>

<item 4>
East Germany–West Germany football rivalry
With the German reunification a special game between the two former countries was planned for 21 November 1990 in Leipzig but was cancelled after a fatal
shooting of a supporter at a game between FC Sachsen Leipzig and FC Berlin by the police on 3 November. West and East Germany had been drawn against each other
for the qualifying of the 1992 UEFA European Football Championship but the latter was withdrawn because of the German reunification.
</item 4>

<item 5>
Foreign relations of France
François Mitterrand, a Socialist, emphasized European unity and the preservation of France's special relationships with its former colonies in the face of
``Anglo - Saxon influence. ''A part of the enacted policies was formulated in the Socialist Party's 110 Propositions for France, the electoral program for the
1981 presidential election. He had a warm and effective relationship with the conservative German Chancellor Helmut Kohl. They promoted French - German
bilateralism in Europe And strengthened military cooperation between the two countries.
</item 5>

<item 6>
Constitutional Movement
The Constitutional Movement was a right wing political group in the United Kingdom. It was formed in 1979 by Andrew Fountaine as the National Front
Constitutional Movement, a splinter group from the National Front. Offering a more moderate alternative to the NF, the Constitutional Movement claimed to have
2000 members by 1980.
</item 6>

<item 7>
Germans
Since the 2006 FIFA World Cup, the internal and external evaluation of Germany's national image has changed. In the annual Nation Brands Index global survey,
Germany became significantly and repeatedly more highly ranked after the tournament. People in 20 different states assessed the country's reputation in terms of
culture, politics, exports, its people and its attractiveness to tourists, immigrants and investments. Germany has been named the world's second most valued
nation among 50 countries in 2010. Another global opinion poll, for the BBC, revealed that Germany is recognised for the most positive influence in the world in
2010. A majority of 59% have a positive view of the country, while 14% have a negative view.
</item 7>

<item 8>
Doris Pack
Doris Pack (born 18 March 1942, Schiffweiler) is a German politician, President of EPP Women ,President of the Robert Schuman Institute and former Member of the
European Parliament 1989-2014. She served as a member of the Bundestag 1974–1983 and 1985–1989. She is a member of the conservative Christian Democratic Union,
part of the European People's Party. Pack is the chair of the EU Committee on Culture and Education (since 2009).
</item 8>

<item 9>
Friedrich Ebert Foundation
The Friedrich Ebert Foundation ("German: Friedrich-Ebert-Stiftung; Abbreviation: FES") is a German political foundation associated with the Social Democratic
Party of Germany (SPD), yet independent of it. Established in 1925 as the political legacy of Friedrich Ebert, Germany's first democratically elected President,
it is the largest and oldest of the German party-associated foundations. It is headquartered in Bonn and Berlin, and has offices and projects in over 100
countries. It is Germany's oldest organisation to promote democracy, political education, and promote students of outstanding intellectual abilities and
personality.
</item 9>

<item 10>
Rolf Jähnichen
Rolf Jähnichen joined the Christian Democratic Union (East Germany) in 1981. (Unlike its west German counterpart, the East German CDU, as part of the country's
National Front alliance was effectively controlled by the country's ruling SED party.) Between 1984 and 1989 Jähnichen was a member of the local council in his
hometown of , on the edge of Leipzig. Between 1989 and 1990 he was a member of the CDU party executive.
</item 10>

<item 11>
European Central Bank
The primary objective of the European Central Bank, as mandated in Article 2 of the Statute of the ECB, is to maintain price stability within the Eurozone. The
basic tasks, as defined in Article 3 of the Statute, are to define and implement the monetary policy for the Eurozone, to conduct foreign exchange operations,
to take care of the foreign reserves of the European System of Central Banks and operation of the financial market infrastructure under the TARGET2 payments
system and the technical platform (currently being developed) for settlement of securities in Europe (TARGET2 Securities). The ECB has, under Article 16 of its
Statute, the exclusive right to authorise the issuance of euro banknotes. Member states can issue euro coins, but the amount must be authorised by the ECB
beforehand.
</item 11>

<item 12>
Angela Merkel
Merkel was born in Hamburg in then-West Germany and moved to East Germany as an infant when her father, a Lutheran clergyman, received a pastorate in Perleberg.
She obtained a doctorate in quantum chemistry in 1986 and worked as a research scientist until 1989. Merkel entered politics in the wake of the Revolutions of
1989, and briefly served as a deputy spokesperson for the first democratically elected East German Government headed by Lothar de Maizière in 1990. Following
German reunification in 1990, Merkel was elected to the Bundestag for the state of Mecklenburg-Vorpommern, and has been reelected ever since. As the protégée of
Chancellor Helmut Kohl, Merkel was appointed as the Federal Minister for Women and Youth in Kohl's government in 1991, and became the Federal Minister for the
Environment, Nature Conservation and Nuclear Safety in 1994. After her party lost the federal election in 1998, Merkel was elected Secretary-General of the CDU
before becoming the party's first female leader two years later in the aftermath of a donations scandal that toppled Wolfgang Schäuble.
</item 12>

<item 13>
European Central Bank
The Executive Board is responsible for the implementation of monetary policy (defined by the Governing Council) and the day-to-day running of the bank. It can
issue decisions to national central banks and may also exercise powers delegated to it by the Governing Council. It is composed of the President of the Bank
(currently Mario Draghi), the Vice-President (currently Vitor Constâncio) and four other members. They are all appointed for non-renewable terms of eight years.
They are appointed "from among persons of recognised standing and professional experience in monetary or banking matters by common accord of the governments of
the Member States at the level of Heads of State or Government, on a recommendation from the Council, after it has consulted the European Parliament and the
Governing Council of the ECB". The Executive Board normally meets every Tuesday.
</item 13>

<item 14>
European Central Bank
The European Central Bank had stepped up the buying of member nations debt. In response to the crisis of 2010, some proposals have surfaced for a collective
European bond issue that would allow the central bank to purchase a European version of US Treasury bills. To make European sovereign debt assets more similar
to a US Treasury, a collective guarantee of the member states' solvency would be necessary.[b] But the German government has resisted this proposal, and other
analyses indicate that "the sickness of the euro" is due to the linkage between sovereign debt and failing national banking systems. If the European central
bank were to deal directly with failing banking systems sovereign debt would not look as leveraged relative to national income in the financially weaker member
states.
</item 14>

<item 15>
European Movement International
The European Movement International is a lobbying association that coordinates the efforts of associations and national councils with the goal of promoting
European integration, and disseminating information about it.
</item 15>

<item 16>
History of the euro
The euro came into existence on 1 January 1999, although it had been a goal of the European Union (EU) and its predecessors since the 1960s. After tough
negotiations, particularly due to opposition from the United Kingdom, the Maastricht Treaty entered into force in 1993 with the goal of creating an economic and
monetary union by 1999 for all EU states except the UK and Denmark (even though Denmark has a fixed exchange rate policy with the euro).
</item 16>

<item 17>
History of Germany (1945–1990)
The intended governing body of Germany was called the Allied Control Council. The commanders - in - chief exercised supreme authority in their respective zones
and acted in concert on questions affecting the whole country. Berlin, which lay in the Soviet (eastern) sector, was also divided into four sectors with the
Western sectors later becoming West Berlin and the Soviet sector becoming East Berlin, capital of East Germany.
</item 17>

<item 18>
European Space Operations Centre
The European Space Operations Centre (ESOC) serves as the main mission control centre for the European Space Agency (ESA) and is located in Darmstadt, Germany.
ESOC's primary function is the operation of unmanned spacecraft on behalf of ESA and the launch and early orbit phases (LEOP) of ESA and third-party missions.
The Centre is also responsible for a range of operations-related activities within ESA and in cooperation with ESA's industry and international partners,
including ground systems engineering, software development, flight dynamics and navigation, development of mission control tools and techniques and space debris
studies.
</item 18>

<item 19>
Philipp Rösler
Rösler joined the FDP and its political youth organization, the Young Liberals, in 1992. He was secretary of the FDP in the state of Lower Saxony from 2000 to
2004 and served as chairman of the FDP parliamentary group in the Lower Saxon state assembly from 2003. From 2001 to 2006, Rösler was a member in the regional
assembly of Hanover (district), where he was also deputy chairman of the parliamentary group. In May 2005, he was elected an observer of the federal FDP
executive committee. He received 95% of the votes, the best result of that party conference. At the state party conference in March 2006, Rösler was elected as
chairman of the Lower Saxon FDP with 96.4% of the votes; he succeeded Walter Hirche, who had decided to step down after twelve years at the helm. In April,
2008, Rösler was confirmed as the Lower Saxon FDP party chairman, receiving 95% of the votes.
</item 19>

<item 20>
Thuringia
In July 2013, there were 41,000 non-Germans by citizenship living in Thuringia (1.9% of the population − among the smallest proportions of any state in
Germany). Nevertheless, the number rose from 33,000 in July 2011, an increase of 24% in only two years. About 4% of the population are migrants (including
persons that already received the German citizenship). The biggest groups of foreigners by citizenship are (as of 2012): Russians (3,100), Poles (3,000),
Vietnamese (2,800), Turks (2,100) and Ukrainians (2,000). The amount of foreigners varies between regions: the college towns Erfurt, Jena, Weimar and Ilmenau
have the highest rates, whereas there are almost no migrants living in the most rural smaller municipalities.
</item 20>

<item 21>
Bernd Hüttemann
Bernd Hüttemann (born December 8, 1970 in Paderborn) is Vice President of the European Movement International and Secretary General of the European Movement
Germany.
</item 21>

<item 22>
European Union law
The European Commission is the main executive body of the European Union. Article 17(1) of the Treaty on European Union states the Commission should "promote
the general interest of the Union" while Article 17(3) adds that Commissioners should be "completely independent" and not "take instructions from any
Government". Under article 17(2), "Union legislative acts may only be adopted on the basis of a Commission proposal, except where the Treaties provide
otherwise." This means that the Commission has a monopoly on initiating the legislative procedure, although the Council is the "de facto catalyst of many
legislative initiatives". The Parliament can also formally request the Commission to submit a legislative proposal but the Commission can reject such a
suggestion, giving reasons. The Commission's President (currently an ex-Luxembourg Prime Minister, Jean-Claude Juncker) sets the agenda for the EU's work.
Decisions are taken by a simple majority vote, usually through a "written procedure" of circulating the proposals and adopting if there are no objections.
</item 22>

<item 23>
Germany
In 2011, 33% of Germans were not members of officially recognised religious associations with special status. Irreligion in Germany is strongest in the former
East Germany, which used to be predominantly Protestant before state atheism, and major metropolitan areas.A 2017 estimate even shows that 37.0% of the German
population were nonconfessional.Islam is the second largest religion in the country. In the 2011 census, 1.9% of the census population (1.52 million people)
gave their religion as Islam, but this figure is deemed unreliable because a disproportionate number of adherents of this religion (and other religions, such as
Judaism) are likely to have made use of their right not to answer the question. Figures from Religionswissenschaftlicher Medien- und Informationsdienst suggest
a figure of 4.4 to 4.7 million (around 5.5% of the population) in 2015. A study conducted by the Federal Office for Migration and Refugees found that between
2011 and 2015 the Muslim population rose by 1.2 million people, mostly due to immigration.
</item 23>

<item 24>
German reunification
Horst Teltschik, Kohl's foreign policy advisor, later recalled that Germany would have paid ``100 billion deutschmarks ''if the Soviets demanded it. The USSR
did not make such great demands, however, with Gorbachev stating in February 1990 that`` The Germans must decide for themselves what path they choose to
follow''. In May 1990 he repeated his remark in the context of NATO membership while meeting Bush, amazing both the Americans and Germans. This removed the last
significant roadblock to Germany being free to choose its international alignments, though Kohl made no secret that he intended for the reunified Germany to
inherit West Germany's seats in NATO and the EC.
</item 24>

<item 25>
Protestantism
In European countries which were most profoundly influenced by the Reformation, Protestantism still remains the most practiced religion. These include the
Nordic countries and the United Kingdom. In other historical Protestant strongholds such as Germany, the Netherlands, Switzerland, Latvia, Estonia and Hungary,
it remains one of the most popular religions. Although Czech Republic was the site of one of the most significant pre-reformation movements, there are only few
Protestant adherents; mainly due to historical reasons like persecution of Protestants by the Catholic Habsburgs, restrictions during the Communist rule, and
also the ongoing secularization. Over the last several decades, religious practice has been declining as secularization has increased. According to a 2012 study
about Religiosity in the European Union in 2012 by Eurobarometer, Protestants made up 12% of the EU population. According to Pew Research Center, Protestants
constituted nearly one fifth (or 17.8%) of the continent's Christian population in 2010. Clarke and Beyer estimate that Protestants constituted 15% of all
Europeans in 2009, while Noll claims that less than 12% of them lived in Europe in 2010.
</item 25>

<item 26>
European Journal of Human Genetics
The European Journal of Human Genetics is a monthly peer-reviewed scientific journal published by the Nature Publishing Group on behalf of the European Society
of Human Genetics. It covers all aspects of human genetics.
</item 26>

<item 27>
States of Germany
The Basic Law of the Federal Republic of Germany, the federal constitution, stipulates that the structure of each Federal State's government must "conform to
the principles of republican, democratic, and social government, based on the rule of law" (Article 28). Most of the states are governed by a cabinet led by a
Ministerpräsident (Minister-President), together with a unicameral legislative body known as the Landtag (State Diet). The states are parliamentary republics
and the relationship between their legislative and executive branches mirrors that of the federal system: the legislatures are popularly elected for four or
five years (depending on the state), and the Minister-President is then chosen by a majority vote among the Landtag's members. The Minister-President appoints a
cabinet to run the state's agencies and to carry out the executive duties of the state's government.
</item 27>

<item 28>
Humanism
This early group was democratically organised, with male and female members participating in the election of the leadership and promoted knowledge of the
sciences, philosophy, and the arts. The Ethical Culture movement was founded in 1876. The movement's founder, Felix Adler, a former member of the Free Religious
Association, conceived of Ethical Culture as a new religion that would retain the ethical message at the heart of all religions. Ethical Culture was religious
in the sense of playing a defining role in people's lives and addressing issues of ultimate concern.
</item 28>

<item 29>
Transportpolizei
After German reunification in 1990 the "Transportpolizei" was dissolved, with some 1200 of its personnel transferring to the (West) German "Bahnpolizei". On
April 1, 1992 the "Bahnpolizei" was taken over by the German Federal Border Guard (now called the German Federal Police).
</item 29>

<item 30>
Strasbourg
Strasbourg (/ˈstræzbɜːrɡ/, French pronunciation: ​[stʁaz.buʁ, stʁas.buʁ]; Alsatian: Strossburi; German: Straßburg, [ˈʃtʁaːsbʊɐ̯k]) is the capital and largest
city of the Alsace-Champagne-Ardenne-Lorraine (ACAL) region in eastern France and is the official seat of the European Parliament. Located close to the border
with Germany, it is the capital of the Bas-Rhin département. The city and the region of Alsace were historically predominantly Alemannic-speaking, hence the
city's Germanic name. In 2013, the city proper had 275,718 inhabitants, Eurométropole de Strasbourg (Greater Strasbourg) had 475,934 inhabitants and the
Arrondissement of Strasbourg had 482,384 inhabitants.
</item 30>

<item 31>
Germans
In 1870, after France attacked Prussia, Prussia and its new allies in Southern Germany (among them Bavaria) were victorious in the Franco-Prussian War. It
created the German Empire in 1871 as a German nation-state, effectively excluding the multi-ethnic Austrian Habsburg monarchy and Liechtenstein. Integrating the
Austrians nevertheless remained a strong desire for many people of Germany and Austria, especially among the liberals, the social democrats and also the
Catholics who were a minority within the Protestant Germany.
</item 31>

<item 32>
Klaus Mehnert
Klaus Mehnert (October 10, 1906, Moscow, Russia – January 2, 1984, Freudenstadt, Germany) was a globetrotting German political scientist and a journalist. As a
scholar, he was a prolific author; as a journalist, he practiced in the USSR as a correspondent, in China as a publisher, and in Germany. He was a professor at
two American universities before World War II. In the late 1970s he authored several books on recent youth led political movements (youth movements) in various
Western countries.
</item 32>

<item 33>
German reunification
The German reunification (German: Deutsche Wiedervereinigung) was the process in 1990 in which the German Democratic Republic (GDR (German: DDR) / East Germany)
became part of the Federal Republic of Germany (FRG (German: BRD) / West Germany) to form the reunited nation of Germany, and when Berlin reunited into a single
city, as provided by its then Grundgesetz constitution Article 23. The end of the unification process is officially referred to as German unity (German:
Deutsche Einheit), celebrated on 3 October (German Unity Day) (German: Tag der deutschen Einheit). Following German reunification, Berlin was once again
designated as the capital of united Germany.
</item 33>

<item 34>
Protestantism
During the Reformation, the term was hardly used outside of the German politics. The word evangelical (German: evangelisch), which refers to the gospel, was
much more widely used for those involved in the religious movement. Nowadays, this word is still preferred among some of the historical Protestant
denominations, above all the ones in the German-speaking area such as the EKD. The German word evangelisch means Protestant, and is different from the German
evangelikal, which refers to churches shaped by Evangelicalism. The English word evangelical usually refers to Evangelical Protestant churches, and therefore
not to Protestantism as a whole. It traces its roots back to the Puritans in England, where Evangelicalism originated, and then was brought to the United
States. The word reformatorisch is used as an alternative for evangelisch in German, and is different from English reformed (German: reformiert), which refers
to churches shaped by ideas of John Calvin, Huldrych Zwingli and other Reformed theologians.
</item 34>

<item 35>
Germans
By the 1860s the Kingdom of Prussia and the Austrian Empire were the two most powerful nations dominated by German-speaking elites. Both sought to expand their
influence and territory. The Austrian Empire – like the Holy Roman Empire – was a multi-ethnic state, but German-speaking people there did not have an absolute
numerical majority; the creation of the Austro-Hungarian Empire was one result of the growing nationalism of other ethnicities especially the Hungarians.
Prussia under Otto von Bismarck would ride on the coat-tails of nationalism to unite all of modern-day Germany. The German Empire ("Second Reich") was created
in 1871 following the proclamation of Wilhelm I as head of a union of German-speaking states, while disregarding millions of its non-German subjects who desired
self-determination from German rule.
</item 35>

<item 36>
History of Germany
The concept of Germany as a distinct region in central Europe can be traced to Roman commander Julius Caesar, who referred to the unconquered area east of the
Rhine as Germania, thus distinguishing it from Gaul (France), which he had conquered. The victory of the Germanic tribes in the Battle of the Teutoburg Forest
(AD 9) prevented annexation by the Roman Empire, although the Roman provinces of Germania Superior and Germania Inferior were established along the Rhine.
Following the Fall of the Western Roman Empire, the Franks conquered the other West Germanic tribes. When the Frankish Empire was divided among Charlemagne's
heirs in 843, the eastern part became East Francia. In 962, Otto I became the first emperor of the Holy Roman Empire, the medieval German state.
</item 36>

<item 37>
European Union law
Although the European Union does not have a codified constitution, like every political body it has laws which "constitute" its basic governance structure. The
EU's primary constitutional sources are the Treaty on European Union (TEU) and the Treaty on the Functioning of the European Union (TFEU), which have been
agreed or adhered to among the governments of all 28 member states. The Treaties establish the EU's institutions, list their powers and responsibilities, and
explain the areas in which the EU can legislate with Directives or Regulations. The European Commission has the initiative to propose legislation. During the
ordinary legislative procedure, the Council (which are ministers from member state governments) and the European Parliament (elected by citizens) can make
amendments and must give their consent for laws to pass. The Commission oversees departments and various agencies that execute or enforce EU law. The "European
Council" (rather than the Council, made up of different government Ministers) is composed of the Prime Ministers or executive Presidents of the member states.
It appoints the Commissioners and the board of the European Central Bank.
</item 37>

<item 38>
Enlargement of the European Union
The EU's predecessor, the European Economic Community, was founded with the Inner Six member states in 1958, when the Treaty of Rome came into force. Since
then, the EU's membership has grown to twenty - eight, with the latest member state being Croatia, which joined in July 2013. The most recent territorial
enlargement of the EU was the incorporation of Mayotte in 2014. The most notable territorial reductions of the EU, and its predecessors, were the exit of
Algeria upon independence in 1962 and the exit of Greenland in 1985.
</item 38>

<item 39>
Germany and the United Nations
Both Germanys were admitted as full members of the United Nations (UN) on 18 September 1973. The two countries eventually merged on 3 October 1990, signifying
an end of the Cold war era. Today, Germany is the third largest contributor to the UN budget, after the United States and Japan, with 190 million US dollars, or
roughly 8% of the UN budget for the 2010 - 11 biennial budget.
</item 39>

<item 40>
Germany
The German government sees development policy as a joint responsibility of the international community. It was the world's third biggest aid donor in 2009 after
the United States and France.In 1999, Chancellor Gerhard Schröder's government defined a new basis for German foreign policy by taking part in the NATO
decisions surrounding the Kosovo War and by sending German troops into combat for the first time since 1945. The governments of Germany and the United States
are close political allies. Cultural ties and economic interests have crafted a bond between the two countries resulting in Atlanticism.
</item 40>

<item 41>
Sigmar Gabriel
Sigmar Hartmut Gabriel (born 12 September 1959) is a German politician who was Minister for Foreign Affairs from 2017 to 2018 and Vice-Chancellor of Germany
from 2013 to 2018. He was Leader of the Social Democratic Party of Germany (SPD) from 2009 to 2017, which made him the party's longest-serving leader since
Willy Brandt. He was the Federal Minister of the Environment from 2005 to 2009 and the Federal Minister for Economic Affairs and Energy from 2013 to 2017. From
1999 to 2003 Gabriel was Prime Minister of Lower Saxony.
</item 41>

<item 42>
Green
In the 1980s green became the color of a number of new European political parties organized around an agenda of environmentalism. Green was chosen for its
association with nature, health, and growth. The largest green party in Europe is Alliance '90/The Greens (German: Bündnis 90/Die Grünen) in Germany, which was
formed in 1993 from the merger of the German Green Party, founded in West Germany in 1980, and Alliance 90, founded during the Revolution of 1989–1990 in East
Germany. In the 2009 federal elections, the party won 10.7% of the votes and 68 out of 622 seats in the Bundestag.
</item 42>

<item 43>
Ivo Visković
He was a member of the Civic Alliance of Serbia (1990-1996) and of Social Democratic Union from its foundation in 1996 until the beginning of his diplomatic
career in 2001, and has been member of the European Movement in Serbia and its Forum on International Relations (he was Forum's chairman from 2006 to 2008)
</item 43>

<item 44>
Germans
Pan-Germanism's origins began in the early 19th century following the Napoleonic Wars. The wars launched a new movement that was born in France itself during
the French Revolution. Nationalism during the 19th century threatened the old aristocratic regimes. Many ethnic groups of Central and Eastern Europe had been
divided for centuries, ruled over by the old Monarchies of the Romanovs and the Habsburgs. Germans, for the most part, had been a loose and disunited people
since the Reformation when the Holy Roman Empire was shattered into a patchwork of states. The new German nationalists, mostly young reformers such as Johann
Tillmann of East Prussia, sought to unite all the German-speaking and ethnic-German (Volksdeutsche) people.
</item 44>

<item 45>
States of Germany
The debate on a new delimitation of the German territory started in 1919 as part of discussions about the new constitution. Hugo Preuss, the father of the
Weimar Constitution, drafted a plan to divide the German Reich into 14 roughly equal-sized states. His proposal was turned down due to opposition of the states
and concerns of the government. Article 18 of the constitution enabled a new delimitation of the German territory but set high hurdles: Three fifth of the votes
handed in, and at least the majority of the population are necessary to decide on the alteration of territory. In fact, until 1933 there were only four changes
in the configuration of the German states: The 7 Thuringian states were merged in 1920, whereby Coburg opted for Bavaria, Pyrmont joined Prussia in 1922, and
Waldeck did so in 1929. Any later plans to break up the dominating Prussia into smaller states failed because political circumstances were not favorable to
state reforms.
</item 45>

<item 46>
European Central Bank
The European Central Bank (ECB; German: Europäische Zentralbank (EZB), French: Banque centrale européenne (BCE)) is the central bank for the euro and
administers monetary policy of the eurozone, which consists of 19 EU member states and is one of the largest currency areas in the world. It is one of the
world's most important central banks and is one of the seven institutions of the European Union (EU) listed in the Treaty on European Union (TEU). The capital
stock of the bank is owned by the central banks of all 28 EU member states. The Treaty of Amsterdam established the bank in 1998, and it is headquartered in
Frankfurt, Germany. As of 2015 the President of the ECB is Mario Draghi, former governor of the Bank of Italy, former member of the World Bank, and former
managing director of the Goldman Sachs international division (2002 -- 2005). The bank primarily occupied the Eurotower prior to, and during, the construction
of the new headquarters.
</item 46>

<item 47>
Germany
Germany has a network of 227 diplomatic missions abroad and maintains relations with more than 190 countries. As of 2011, Germany is the largest contributor to
the budget of the European Union (providing 20%) and the third largest contributor to the UN (providing 8%). Germany is a member of NATO, the OECD, the G8, the
G20, the World Bank and the IMF. It has played an influential role in the European Union since its inception and has maintained a strong alliance with France
and all neighbouring countries since 1990. Germany promotes the creation of a more unified European political, economic and security apparatus.The development
policy of Germany is an independent area of foreign policy. It is formulated by the Federal Ministry for Economic Cooperation and Development and carried out by
the implementing organisations. The German government sees development policy as a joint responsibility of the international community.
</item 47>

<item 48>
GOVECS
GOVECS GmbH, headquartered in Munich, Germany, manufactures a variety of electric vehicles distributed under its own brand or developed and produced for other
brands. Production of all vehicles takes place in the company’s own factory in Wroclaw, Poland. The main product line is one of electric scooters marketed to
private users as well as to fleet operators, such as delivery services, in a transport version under the GOVECS GO! brand. The company markets its GOVECS GO!
electric scooters in the US and 17 European countries. The core markets are Germany, France, Spain, and Portugal, as well as the Benelux countries. According to
the company, it delivers some 3.500 vehicles every year, pursuing a strong growth course.
</item 48>

<item 49>
European Union law
[citation needed] Since Ireland refused to consent to changes in the Treaty of Lisbon 2007, there remains one Commissioner for each of the 28 member states,
including the President and the High Representative for Foreign and Security Policy (currently Federica Mogherini). The Commissioners (and most importantly, the
portfolios they will hold) are bargained over intensively by the member states. The Commissioners, as a block, are then subject to a qualified majority vote of
the Council to approve, and majority approval of the Parliament. The proposal to make the Commissioners be drawn from the elected Parliament, was not adopted in
the Treaty of Lisbon. This means Commissioners are, through the appointment process, the unelected subordinates of member state governments.
</item 49>

<item 50>
European Rapid Operational Force
The European Rapid Operational Force (EUROFOR) was a multinational rapid reaction force composed of forces from four states of the European Union: Italy,
France, Portugal and Spain. It had a permanent staff capable of commanding operations, involving commitments of up to a Light Division in size. Eurofor was
formed in May 1995 in Lisbon, and was answerable to the Western European Union (WEU) directly. It was tasked with performing Petersberg tasks, including
humanitarian, peacekeeping and peace enforcement missions. With the merger of several WEU elements into the European Union, Eurofor had by and large become part
of the Common Security and Defence Policy. It was eventually transformed into an EU Battlegroup and was on standby from 1 July until 31 December 2011. On 2 July
2012, Eurofor was dissolved.
</item 50>
=== END ITEM id=3fa8b9942c98ab59 ===
