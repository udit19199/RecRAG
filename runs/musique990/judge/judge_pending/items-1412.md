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

=== ITEM id=543231f160c5af7d ===
Gold sentences and facts:
Sentence 0: The Code of Conduct and the Vietnam War is a report from an individual research project conducted by John McCain, Commander, United States Navy, at the National War College. It has a 44 pages and was released on April 8, 1974.
  Fact 0.0: The Code of Conduct and the Vietnam War is a report from an individual research project.
  Fact 0.1: The research project was conducted by John McCain, Commander, United States Navy, at the National War College.
  Fact 0.2: The report has 44 pages.
  Fact 0.3: The report was released on April 8, 1974.
Sentence 1: Kerry chaired the Senate Select Committee on POW/MIA Affairs from 1991 to 1993. The committee's report, which Kerry endorsed, stated there was "no compelling evidence that proves that any American remains alive in captivity in Southeast Asia." In 1994 the Senate passed a resolution, sponsored by Kerry and fellow Vietnam veteran John McCain, that called for an end to the existing trade embargo against Vietnam; it was intended to pave the way for normalization. In 1995, President Bill Clinton normalized diplomatic relations with the country of Vietnam.
  Fact 1.0: Kerry chaired the Senate Select Committee on POW/MIA Affairs from 1991 to 1993.
  Fact 1.1: The committee's report, which Kerry endorsed, stated there was "no compelling evidence that proves that any American remains alive in captivity in Southeast Asia."
  Fact 1.2: In 1994 the Senate passed a resolution sponsored by Kerry and fellow Vietnam veteran John McCain.
  Fact 1.3: The 1994 resolution called for an end to the existing trade embargo against Vietnam.
  Fact 1.4: The 1994 resolution was intended to pave the way for normalization.
  Fact 1.5: In 1995, President Bill Clinton normalized diplomatic relations with the country of Vietnam.

Retrieved items:
<item 1>
John Kerry
During the night of December 2 and early morning of December 3, 1968, Kerry was in charge of a small boat operating near a peninsula north of Cam Ranh Bay
together with a Swift boat (PCF-60). According to Kerry and the two crewmen who accompanied him that night, Patrick Runyon and William Zaladonis, they surprised
a group of Vietnamese men unloading sampans at a river crossing, who began running and failed to obey an order to stop. As the men fled, Kerry and his crew
opened fire on the sampans and destroyed them, then rapidly left. During this encounter, Kerry received a shrapnel wound in the left arm above the elbow. It was
for this injury that Kerry received his first Purple Heart Medal.
</item 1>

<item 2>
North American Free Trade Agreement
Prior to sending it to the United States Senate Clinton added two side agreements, The North American Agreement on Labor Cooperation (NAALC) and the North
American Agreement on Environmental Cooperation (NAAEC), to protect workers and the environment, plus allay the concerns of many House members. It also required
U.S. partners to adhere to environmental practices and regulations similar to its own.
</item 2>

<item 3>
Leaders of the Vietnam War
He left his country on a French steamer in 1911 and traveled extensively around the world participating actively in the Communist International before returning
to Vietnam in 1941. He then organized and led the Viet Minh to fight for Vietnamese Independence. He became more popular for his declaration of Vietnam
independence from France, which paraphrased a part of the U.S declaration of independence that says ``All men are created equal... ''Since 1945, he became a
prime minister and president of the Democratic Republic of Vietnam (North Vietnam). In the late 1950s, Ho Chi Minh organized another communist guerrilla
movement widely known as Viet Cong in South Vietnam.
</item 3>

<item 4>
John Darsee
John Darsee obtained his undergraduate education at the University of Notre Dame, then went to medical school at Indiana University, where he received a degree
in 1974.
</item 4>

<item 5>
Korean War
A major consideration was the possible Soviet reaction in the event that the US intervened. The Truman administration was fretful that a war in Korea was a
diversionary assault that would escalate to a general war in Europe once the United States committed in Korea. At the same time, "[t]here was no suggestion from
anyone that the United Nations or the United States could back away from [the conflict]". Yugoslavia–a possible Soviet target because of the Tito-Stalin
Split—was vital to the defense of Italy and Greece, and the country was first on the list of the National Security Council's post-North Korea invasion list of
"chief danger spots". Truman believed if aggression went unchecked a chain reaction would be initiated that would marginalize the United Nations and encourage
Communist aggression elsewhere. The UN Security Council approved the use of force to help the South Koreans and the US immediately began using what air and
naval forces that were in the area to that end. The Administration still refrained from committing on the ground because some advisers believed the North
Koreans could be stopped by air and naval power alone.
</item 5>

<item 6>
John Kerry
In his 2004 presidential campaign, Kerry criticized George W. Bush for the Iraq War. He and his running mate, North Carolina Senator John Edwards, lost the
election, finishing 35 electoral votes behind Bush and Vice President Dick Cheney. Kerry returned to the Senate, becoming Chairman of the Senate Committee on
Small Business and Entrepreneurship in 2007 and then of the Foreign Relations Committee in 2009. In January 2013, Kerry was nominated by President Barack Obama
to succeed outgoing Secretary of State Hillary Clinton and then confirmed by the U.S. Senate, assuming the office on February 1, 2013.
</item 6>

<item 7>
Steven Lamy
Steven Lamy is a professor of international relations and a Vice Dean for the USC Dana and David Dornsife College of Letters, Arts and Sciences at the
University of Southern California. He is also a past Director of the University of Southern California School of International Relations.
</item 7>

<item 8>
2004 United States presidential election
The following week, John Edwards won the South Carolina primary and finished a strong second in Oklahoma to Clark. Lieberman dropped out of the campaign the
following day. Kerry dominated throughout February and his support quickly snowballed as he won caucuses and primaries, taking in a string of wins in Michigan,
Washington, Maine, Tennessee, Washington, D.C., Nevada, Wisconsin, Utah, Hawaii, and Idaho. Clark and Dean dropped out during this time, leaving Edwards as the
only real threat to Kerry. Kucinich and Sharpton continued to run despite poor results at the polls.
</item 8>

<item 9>
Ron Ehrenreich
Ron Ehrenreich (born 1950) is an American credit union officer and teacher. He was the Vice-Presidential candidate for the Socialist Party USA in the 1988
United States presidential election, as the running mate of Willa Kenoyer. The ticket received 3,882 votes, 2,587 of the votes came from New Jersey. He has been
the treasurer of the Syracuse Cooperative Federal Credit Union since its opening in 1982. He later ran as a Green Party candidate for Onondaga County, New York
Comptroller in 1999. Ron is married to Sondra Roth, and has two children, Hanah and Sam.
</item 9>

<item 10>
The Code of Conduct and the Vietnam Prisoners of War
The Code of Conduct and the Vietnam War is a report from an individual research project conducted by John McCain, Commander, United States Navy, at the National
War College. It has a 44 pages and was released on April 8, 1974.
</item 10>

<item 11>
Jason Hu
Hu attended, then known as Big Tiger. He had relatively low friends, but that didn't matter. All that Jason Hu cared about was success. After graduating from
Taichung Municipal First High School, then known as Chu-jen (居仁, Hanyu Pinyin: Juren) High School, Jason Hu attended National Chengchi University where he
studied in the Diplomatic Studies Department, graduating in 1970. He attended the University of South Carolina from 1971–73 and pursued a master's degree in
international studies but had to withdraw due to his father's ailing health. He later studied in the United Kingdom, first to the University of Southampton,
where he studied International Relations, then to Balliol College, University of Oxford, where he received his PhD in International Relations in 1984.
</item 11>

<item 12>
Philip Hallie
Philip Paul Hallie (1922–1994) was an author, philosopher and professor at Wesleyan University for 32 years. During World War II he served in the US Army. His
degrees were from Harvard, Oxford (where he was a Rhodes Scholar at Jesus College from 1949 to 1951) and Grinnell College.
</item 12>

<item 13>
Leslie Kirwan
Leslie A. Kirwan is an American government official and college administrator who currently serves as the Faculty of Arts and Sciences Dean for Administration
and Finance at Harvard University.
</item 13>

<item 14>
Sharon Negele
Sharon Negele is a member of the Indiana House of Representatives. She holds a bachelor's degree from Western Michigan University and a master's degree from the
University of Houston.
</item 14>

<item 15>
Ken Hachikian
He received his BA in Economics and MBA from Harvard University. As a financial and operating executive, he worked for 9 years with The Boston Consulting Group,
advising Fortune 1000 companies on corporate, financial and operational strategies. From 1991 to 1994, Hachikian served as President of LINC Scientific Leasing,
Inc., and, from 1983 to 1989, as President and CEO of Wellesley Medical Management, Inc. He is the Board Chairman of the Cambridge Heart, Inc.
</item 15>

<item 16>
John Kerry
In the State Department, Kerry quickly earned a reputation "for being aloof, keeping to himself, and not bothering to read staff memos." Career State Department
officials have complained that power has become too centralized under Kerry's leadership, which slows department operations when Kerry is on one of his frequent
overseas trips. Others in State describe Kerry as having "a kind of diplomatic attention deficit disorder" as he shifts from topic to topic instead of focusing
on long-term strategy. When asked whether he was traveling too much, he responded, "Hell no. I'm not slowing down." Despite Kerry's early achievements, morale
at State is lower than under Hillary Clinton according to department employees. However, after Kerry's first six months in the State Department, a Gallup poll
found he had high approval ratings among Americans as Secretary of State. After a year, another poll showed Kerry's favorability continued to rise. Less than
two years into Kerry's term, the Foreign Policy Magazine's 2014 Ivory Tower survey of international relations scholars asked, "Who was the most effective U.S.
Secretary of State in the past 50 years?"; John Kerry and Lawrence Eagleburger tied for 11th place out of the 15 confirmed Secretaries of State in that period.
</item 16>

<item 17>
Edward Cochrane McLean
Born on October 16, 1903, in Hoosick Falls, New York, McLean received an Artium Baccalaureus degree from Williams College in 1924 and a Bachelor of Laws from
Harvard Law School in 1929. While at Harvard, he served on the "Harvard Law Review" with Lee Pressman and knew Alger Hiss. (In the mid-1930s, both Pressman and
Hiss became members of the Ware Group, a Soviet underground apparatus founded by Harold Ware, succeeded by Whittaker Chambers).
</item 17>

<item 18>
John Kerry
On April 22, 1971, Kerry appeared before a U.S. Senate committee hearing on proposals relating to ending the war. The day after this testimony, Kerry
participated in a demonstration with thousands of other veterans in which he and other Vietnam War veterans threw their medals and service ribbons over a fence
erected at the front steps of the United States Capitol building to dramatize their opposition to the war. Jack Smith, a Marine, read a statement explaining why
the veterans were returning their military awards to the government. For more than two hours, almost 1000 angry veterans tossed their medals, ribbons, hats,
jackets, and military papers over the fence. Each veteran gave his or her name, hometown, branch of service and a statement. Kerry threw some of his own
decorations and awards as well as some given to him by other veterans to throw. As Kerry threw his decorations over the fence, his statement was: "I'm not doing
this for any violent reasons, but for peace and justice, and to try and make this country wake up once and for all."
</item 18>

<item 19>
John Kerry
Kerry was born in Aurora, Colorado and attended boarding school in Massachusetts and New Hampshire. He graduated from Yale University class of 1966 with a
political science major. Kerry enlisted in the Naval Reserve in 1966, and during 1968–1969 served an abbreviated four-month tour of duty in South Vietnam as
officer-in-charge (OIC) of a Swift Boat. For that service, he was awarded combat medals that include the Silver Star Medal, Bronze Star Medal, and three Purple
Heart Medals. Securing an early return to the United States, Kerry joined the Vietnam Veterans Against the War organization in which he served as a nationally
recognized spokesman and as an outspoken opponent of the Vietnam War. He appeared in the Fulbright Hearings before the Senate Committee on Foreign Affairs where
he deemed United States war policy in Vietnam to be the cause of war crimes.
</item 19>

<item 20>
John Kerry
In 1996, Kerry faced a difficult re-election fight against Governor William Weld, a popular Republican incumbent who had been re-elected in 1994 with 71% of the
vote. The race was covered nationwide as one of the most closely watched Senate races that year. Kerry and Weld held several debates and negotiated a campaign
spending cap of $6.9 million at Kerry's Beacon Hill townhouse. Both candidates spent more than the cap, with each camp accusing the other of being first to
break the agreement. During the campaign, Kerry spoke briefly at the 1996 Democratic National Convention. Kerry won re-election with 53 percent to Weld's 45
percent.
</item 20>

<item 21>
2004 United States presidential election
In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island
primaries and the Minnesota caucuses. Dean, despite having withdrawn from the race two weeks earlier, won his home state of Vermont. Edwards finished only
slightly behind Kerry in Georgia, but, failing to win a single state other than South Carolina, chose to withdraw from the presidential race. Sharpton followed
suit a couple weeks later. Kuninch did not leave the race officially until July.
</item 21>

<item 22>
Dwight D. Eisenhower
Eisenhower responded to the French defeat with the formation of the SEATO (Southeast Asia Treaty Organization) Alliance with the U.K., France, New Zealand and
Australia in defense of Vietnam against communism. At that time the French and Chinese reconvened Geneva peace talks; Eisenhower agreed the U.S. would
participate only as an observer. After France and the Communists agreed to a partition of Vietnam, Eisenhower rejected the agreement, offering military and
economic aid to southern Vietnam. Ambrose argues that Eisenhower, by not participating in the Geneva agreement, had kept the U.S out of Vietnam; nevertheless,
with the formation of SEATO, he had in the end put the U.S. back into the conflict.
</item 22>

<item 23>
2004 United States presidential election
On July 6, John Kerry selected John Edwards as his running mate, shortly before the 2004 Democratic National Convention in Boston, held later that month. Days
before Kerry announced Edwards as his running mate, Kerry gave a short list of three candidates: Sen John Edwards, Rep Dick Gephardt, and Gov Tom Vilsack.
Heading into the convention, the Kerry/Edwards ticket unveiled their new slogan—a promise to make America "stronger at home and more respected in the world."
Kerry made his Vietnam War experience the prominent theme of the convention. In accepting the nomination, he began his speech with, "I'm John Kerry and I'm
reporting for duty." He later delivered what may have been the speech's most memorable line when he said, "the future doesn't belong to fear, it belongs to
freedom", a quote that later appeared in a Kerry/Edwards television advertisement.
</item 23>

<item 24>
William Coperthwaite
William Coperthwaite attended Bowdoin College in Brunswick, Maine, where he majored in art history. His extra-curricular activities included track and pole
vaulting, and he served as vice-president of the Outing Club. He later enrolled in the innovative Putney Graduate School of Teacher Education (Antioch
University New England) Master's degree program and in 1972 was awarded a Ph.D in education from Harvard University. Coperthwaite's Harvard research examined
the process of instructing groups of students on yurt construction. His dissertation was on native Alaskan culture. One of the many yurts he built leading
student groups (in 1976 on the new campus of World College West in Marin County, California) became the subject of a student-composed song; "Yurt Fever". Its
final verse concluded with "...a person can stray all over the place, but a Yurt is always a round".
</item 24>

<item 25>
Dwight D. Eisenhower
In late 1954, Gen. J. Lawton Collins was made ambassador to "Free Vietnam" (the term South Vietnam came into use in 1955), effectively elevating the country to
sovereign status. Collins' instructions were to support the leader Ngo Dinh Diem in subverting communism, by helping him to build an army and wage a military
campaign. In February 1955, Eisenhower dispatched the first American soldiers to Vietnam as military advisors to Diem's army. After Diem announced the formation
of the Republic of Vietnam (RVN, commonly known as South Vietnam) in October, Eisenhower immediately recognized the new state and offered military, economic,
and technical assistance.
</item 25>

<item 26>
Gerald Koocher
Gerald Koocher earned an undergraduate degree in psychology from Boston University in 1968. He completed a master's degree (1970) and Ph.D. (1972) in clinical
psychology from the University of Missouri. He worked full-time at Boston's Children's Hospital from 1971 to 2001, ultimately serving as chief of psychology.
While at Boston Children's, he was an associate professor at Harvard Medical School. In June 2001 he became a professor and dean of the School of Nursing and
Health Sciences at Simmons College in Boston. He later served as associate provost at Simmons, while continuing part-time service at Boston Children's Hospital
and Harvard Medical School. He began serving as dean of the College of Science and Health at DePaul University on July 1, 2013. In September, 2018 he began
serving as Provost and Senior Vice President for Academic Affairs at Quincy College.
https://www.patriotledger.com/news/20180717/quincy-college-hires-first-ever-provost
</item 26>

<item 27>
2004 United States presidential election
The first debate was held on September 30 at the University of Miami, moderated by Jim Lehrer of PBS. During the debate, slated to focus on foreign policy,
Kerry accused Bush of having failed to gain international support for the 2003 Invasion of Iraq, saying the only countries assisting the U.S. during the
invasion were the United Kingdom and Australia. Bush replied to this by saying, "Well, actually, he forgot Poland." Later, a consensus formed among mainstream
pollsters and pundits that Kerry won the debate decisively, strengthening what had come to be seen as a weak and troubled campaign. In the days after, coverage
focused on Bush's apparent annoyance with Kerry and numerous scowls and negative facial expressions.
</item 27>

<item 28>
John Kerry
During his tour on the guided missile frigate USS Gridley, Kerry requested duty in South Vietnam, listing as his first preference a position as the commander of
a Fast Patrol Craft (PCF), also known as a "Swift boat." These 50-foot (15 m) boats have aluminum hulls and have little or no armor, but are heavily armed and
rely on speed. "I didn't really want to get involved in the war", Kerry said in a book of Vietnam reminiscences published in 1986. "When I signed up for the
swift boats, they had very little to do with the war. They were engaged in coastal patrolling and that's what I thought I was going to be doing." However, his
second choice of billet was on a river patrol boat, or "PBR", which at the time was serving a more dangerous duty on the rivers of Vietnam.
</item 28>

<item 29>
Dwight D. Eisenhower
Two controversies during the campaign tested him and his staff, but did not affect the campaign. One involved a report that Nixon had improperly received funds
from a secret trust. Nixon spoke out adroitly to avoid potential damage, but the matter permanently alienated the two candidates. The second issue centered on
Eisenhower's relented decision to confront the controversial methods of Joseph McCarthy on his home turf in a Wisconsin appearance. Just two weeks prior to the
election, Eisenhower vowed to go to Korea and end the war there. He promised to maintain a strong commitment against Communism while avoiding the topic of NATO;
finally, he stressed a corruption-free, frugal administration at home.
</item 29>

<item 30>
John Kerry
Kerry told Christianity Today in October 2004 "I'm a Catholic and I practice, but at the same time I have an open-mindedness to many other expressions of
spirituality that come through different religions... I've spent some time reading and thinking about religion and trying to study it, and I've arrived at not
so much a sense of the differences, but a sense of the similarities in so many ways." He said that he believed that the Torah, the Qur'an, and the Bible all
share a fundamental story which connects with readers.
</item 30>

<item 31>
James T. Schleifer
James Thomas Schleifer is an American historian, and emeritus Dean of the Mother Irene Gill Memorial Library, and professor at the College of New Rochelle.
</item 31>

<item 32>
Museum of Trade Ceramics
The Museum of Trade Ceramics is located in Hoi An, central Vietnam. It is a museum showcasing the origins and history of the town and the region in the context
of historic trade and relationships with foreign nations such as China, India, Japan, the Philippines and Thailand. The building housing the museum is itself an
attractively restored traditional wooden house of Hoi An's old quarter, which, on account of design similarity and a historically significant local Japanese
trading community, is likened to those of Kyoto.
</item 32>

<item 33>
Robert R. Garwood
Often cited as the last verified American POW from the Vietnam War, Garwood was taken to North Vietnam in 1969, and reportedly was released in 1973 along with
the other American POWs. However, he did not return to the United States until March 22, 1979.
</item 33>

<item 34>
James R. Rush
James Robert Rush is an American historian, writer, editor, researcher, essayist, consultant and professor. Rush studied modern Southeast Asian history at Yale
University. Rush obtained a PhD degree from Yale University in 1977. As a public historian, Rush is an expert on modern Southeast Asia. As an educator, Rush is
an associate professor of history in the School for Historical, Philosophical and Religious Studies of the College of Liberal Arts and Sciences at Arizona State
University in Tempe, Arizona. He has served as Director of Arizona State University's Program for Southeast Asian Studies and as Associate Chair of the History
Department of the university. As a consultant, Rush worked with The Asia Society, El Colegio de México, and the Rockefeller Brothers Fund. As a researcher,
Rush's most recent research in Indonesia was conducted under the Fulbright Senior Scholarship Program.
</item 34>

<item 35>
Vern McGrew
McGrew undertook post-graduate study at the University of Texas and later the University of Texas Law School. He signed up for military service from 1954 to
1956. He did not take part in athletics in his later life and instead used his studies to gain a placement at Humble Oil, at which he spent 30 years of his
working life. He retired in the 1980s and lived until the age of 82. He died at Methodist Hospital in Houston.
</item 35>

<item 36>
2004 United States presidential election
In the afternoon Ohio's Secretary of State, Ken Blackwell, announced that it was statistically impossible for the Democrats to make up enough valid votes in the
provisional ballots to win. At the time provisional ballots were reported as numbering 140,000 (and later estimated to be only 135,000). Faced with this
announcement, John Kerry conceded defeat. Had Kerry won Ohio, he would have won the election despite losing the national popular vote by over 3 million votes, a
complete reversal of the 2000 election when Bush won the presidency despite losing the popular vote to Al Gore by over 500,000 votes.
</item 36>

<item 37>
John Kerry
Kerry chaired the Senate Select Committee on POW/MIA Affairs from 1991 to 1993. The committee's report, which Kerry endorsed, stated there was "no compelling
evidence that proves that any American remains alive in captivity in Southeast Asia." In 1994 the Senate passed a resolution, sponsored by Kerry and fellow
Vietnam veteran John McCain, that called for an end to the existing trade embargo against Vietnam; it was intended to pave the way for normalization. In 1995,
President Bill Clinton normalized diplomatic relations with the country of Vietnam.
</item 37>

<item 38>
2004 United States presidential election
Bush focused his campaign on national security, presenting himself as a decisive leader and contrasted Kerry as a "flip-flopper." This strategy was designed to
convey to American voters the idea that Bush could be trusted to be tough on terrorism while Kerry would be "uncertain in the face of danger." Bush (just as his
father did with Dukakis in the 1988 election) also sought to portray Kerry as a "Massachusetts liberal" who was out of touch with mainstream Americans. One of
Kerry's slogans was "Stronger at home, respected in the world." This advanced the suggestion that Kerry would pay more attention to domestic concerns; it also
encapsulated Kerry's contention that Bush had alienated American allies by his foreign policy.
</item 38>

<item 39>
John Kerry
In the 2004 Democratic presidential primaries, John Kerry defeated several Democratic rivals, including Sen. John Edwards (D-North Carolina.), former Vermont
Governor Howard Dean and retired Army General Wesley Clark. His victory in the Iowa caucuses is widely believed to be the tipping point where Kerry revived his
sagging campaign in New Hampshire and the February 3, 2004, primary states like Arizona, South Carolina and New Mexico. Kerry then went on to win landslide
victories in Nevada and Wisconsin. Kerry thus won the Democratic nomination to run for President of the United States against incumbent George W. Bush. On July
6, 2004, he announced his selection of John Edwards as his running mate. Democratic strategist Bob Shrum, who was Kerry's 2004 campaign adviser, wrote an
article in Time magazine claiming that after the election, Kerry had said that he wished he'd never picked Edwards, and that the two have since stopped speaking
to each other. In a subsequent appearance on ABC's This Week, Kerry refused to respond to Shrum's allegation, calling it a "ridiculous waste of time."
</item 39>

<item 40>
John Kerry
During his bid to be elected president in 2004, Kerry frequently criticized President George W. Bush for the Iraq War. While Kerry had initially voted in
support of authorizing President Bush to use force in dealing with Saddam Hussein, he voted against an $87 billion supplemental appropriations bill to pay for
the subsequent war. His statement on March 16, 2004, "I actually did vote for the $87 billion before I voted against it," helped the Bush campaign to paint him
as a flip-flopper and has been cited as contributing to Kerry's defeat.
</item 40>

<item 41>
Treaty of Versailles
After the Versailles conference, Democratic President Woodrow Wilson claimed that ``at last the world knows America as the savior of the world! ''However, the
Republican Party, led by Henry Cabot Lodge, controlled the US Senate after the election of 1918, and the senators were divided into multiple positions on the
Versailles question. It proved possible to build a majority coalition, but impossible to build a two - thirds coalition that was needed to pass a treaty.
</item 41>

<item 42>
2004 United States presidential election
Bush and Kerry met for the third and final debate at Arizona State University on October 13. 51 million viewers watched the debate which was moderated by Bob
Schieffer of CBS News. However, at the time of the ASU debate, there were 15.2 million viewers tuned in to watch the Major League Baseball playoffs broadcast
simultaneously. After Kerry, responding to a question about gay rights, reminded the audience that Vice President Cheney's daughter was a lesbian, Cheney
responded with a statement calling himself "a pretty angry father" due to Kerry using Cheney's daughter's sexual orientation for his political purposes.
</item 42>

<item 43>
John Kerry
Most analyses place Kerry's voting record on the left within the Senate Democratic caucus. During the 2004 presidential election he was portrayed as a staunch
liberal by conservative groups and the Bush campaign, who often noted that in 2003 Kerry was rated the National Journal's top Senate liberal. However, that
rating was based only upon voting on legislation within that past year. In fact, in terms of career voting records, the National Journal found that Kerry is the
11th most liberal member of the Senate. Most analyses find that Kerry is at least slightly more liberal than the typical Democratic Senator. Kerry has stated
that he opposes privatizing Social Security, supports abortion rights for adult women and minors, supports same-sex marriage, opposes capital punishment except
for terrorists, supports most gun control laws, and is generally a supporter of trade agreements. Kerry supported the North American Free Trade Agreement and
Most Favored Nation status for China, but opposed the Central American Free Trade Agreement.[citation needed]
</item 43>

<item 44>
APEC Vietnam 2006
APEC Vietnam 2006 was a series of political meetings held around Vietnam between the 21 member economies of the Asia-Pacific Economic Cooperation during 2006.
Various meetings were held across Vietnam in 2006. Leaders from all the member countries met from 18 to 19 November 2006 in Hanoi. Notable objectives that APEC
Vietnam 2006 aimed to achieve included advancing free trade and investments, enhancing human security and building stronger societies and a more dynamic and
harmonious community. The theme surrounding this APEC meeting was towards a dynamic community for sustainable development and prosperity.
</item 44>

<item 45>
Perry Belmont
He attended Everest Military Academy in Hamden, Connecticut; and graduated from Harvard College in 1872; attended the law school in the University of Berlin;
and graduated from the Columbia Law School in 1876. He was admitted to the bar that same year.
</item 45>

<item 46>
John Kerry
After returning to the United States, Kerry joined the Vietnam Veterans Against the War (VVAW). Then numbering about 20,000, VVAW was considered by some
(including the administration of President Richard Nixon) to be an effective, if controversial, component of the antiwar movement. Kerry participated in the
"Winter Soldier Investigation" conducted by VVAW of U.S. atrocities in Vietnam, and he appears in a film by that name that documents the investigation.
According to Nixon Secretary of Defense Melvin Laird, "I didn't approve of what he did, but I understood the protesters quite well", and he declined two
requests from the Navy to court martial Reserve Lieutenant Kerry over his antiwar activity.
</item 46>

<item 47>
1968 United States presidential election
Incumbent Democratic President Lyndon B. Johnson had been the early front - runner for his party's nomination, but he announced his withdrawal from the race
after anti-Vietnam War candidate Eugene McCarthy finished second in the New Hampshire primary. McCarthy, former Attorney General Robert F. Kennedy, and Vice
President Humphrey emerged as the three major candidates in the Democratic primaries until Kennedy was assassinated in June 1968. Humphrey won the presidential
nomination at the 1968 Democratic National Convention, which saw numerous anti-war protests. Nixon entered the 1968 Republican primaries as the front - runner,
and he defeated Nelson Rockefeller, Ronald Reagan, and other candidates at the 1968 Republican National Convention to win his party's nomination. Governor
George Wallace of Alabama ran on the American Independent Party ticket, campaigning in favor of racial segregation.
</item 47>

<item 48>
Roger Kanet
Roger E. Kanet is an American professor, author and researcher. Before 1994, his work focused mainly on the Cold War, but now he looks at issues of nationalism
and Russian foreign policy. He has been the Associate Vice Chancellor and Chair of the Political Science Department at the University of Illinois at
Urbana-Champaign, and Dean of the School of International Studies at the University of Miami.
</item 48>

<item 49>
John Kerry
Kerry established a separate political action committee, Keeping America's Promise, which declared as its mandate "A Democratic Congress will restore
accountability to Washington and help change a disastrous course in Iraq", and raised money and channeled contributions to Democratic candidates in state and
federal races. Through Keeping America's Promise in 2005, Kerry raised over $5.5 million for other Democrats up and down the ballot. Through his campaign
account and his political action committee, the Kerry campaign operation generated more than $10 million for various party committees and 179 candidates for the
U.S. House, Senate, state and local offices in 42 states focusing on the midterm elections during the 2006 election cycle. "Cumulatively, John Kerry has done as
much if not more than any other individual senator", Hassan Nemazee, the national finance chairman of the DSCC said.
</item 49>

<item 50>
2004 United States presidential election
The morning after the election, the major candidates were neck and neck. It was clear that the result in Ohio, along with two other states who had still not
declared (New Mexico and Iowa), would decide the winner. Bush had established a lead of around 130,000 votes but the Democrats pointed to provisional ballots
that had yet to be counted, initially reported to number as high as 200,000. Bush had preliminary leads of less than 5% of the vote in only four states, but if
Iowa, Nevada and New Mexico had all eventually gone to Kerry, a win for Bush in Ohio would have created a 269–269 tie in the Electoral College. The result of an
electoral tie would cause the election to be decided in the House of Representatives with each state casting one vote, regardless of population. Such a scenario
would almost certainly have resulted in a victory for Bush, as Republicans controlled more House delegations. Therefore, the outcome of the election hinged
solely on the result in Ohio, regardless of the final totals elsewhere.
</item 50>
=== END ITEM id=543231f160c5af7d ===

=== ITEM id=94c01638e54ba38c ===
Gold sentences and facts:
Sentence 0: Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film directed by Boris Malagurski about Belgrade, the capital of Serbia. The documentary film had its world premiere on 19 October 2013 at Sava Centar in Belgrade and was aired on Radio Television Serbia on 20 October 2014.
  Fact 0.0: Belgrade, also known as Belgrade with Boris Malagurski, is a 2013 Serbian documentary film.
  Fact 0.1: The film Belgrade was directed by Boris Malagurski.
  Fact 0.2: The film Belgrade is about Belgrade, the capital of Serbia.
  Fact 0.3: The film Belgrade had its world premiere on 19 October 2013 at Sava Centar in Belgrade.
  Fact 0.4: The film Belgrade was aired on Radio Television Serbia on 20 October 2014.
Sentence 1: Tito was interred in a mausoleum in Belgrade, which forms part of a memorial complex in the grounds of the Museum of Yugoslav History (formerly called "Museum 25 May" and "Museum of the Revolution"). The actual mausoleum is called House of Flowers (Kuća Cveća) and numerous people visit the place as a shrine to "better times". The museum keeps the gifts Tito received during his presidency. The collection also includes original prints of Los Caprichos by Francisco Goya, and many others. The Government of Serbia has planned to merge it into the Museum of the History of Serbia. At the time of his death, speculation began about whether his successors could continue to hold Yugoslavia together. Ethnic divisions and conflict grew and eventually erupted in a series of Yugoslav wars a decade after his death.
  Fact 1.0: Tito was interred in a mausoleum in Belgrade.
  Fact 1.1: The mausoleum forms part of a memorial complex in the grounds of the Museum of Yugoslav History.
  Fact 1.2: The Museum of Yugoslav History was formerly called 'Museum 25 May' and 'Museum of the Revolution'.
  Fact 1.3: The actual mausoleum is called House of Flowers (Kuća Cveća).
  Fact 1.4: Numerous people visit the House of Flowers as a shrine to 'better times'.
  Fact 1.5: The museum keeps the gifts Tito received during his presidency.
  Fact 1.6: The museum's collection also includes original prints of Los Caprichos by Francisco Goya, and many others.
  Fact 1.7: The Government of Serbia has planned to merge the Museum of Yugoslav History into the Museum of the History of Serbia.
  Fact 1.8: At the time of Tito's death, speculation began about whether his successors could continue to hold Yugoslavia together.
  Fact 1.9: Ethnic divisions and conflict grew after Tito's death.
  Fact 1.10: Ethnic divisions and conflict eventually erupted in a series of Yugoslav wars a decade after Tito's death.
Sentence 2: Media in Pristina have followed all elections held in Kosova, especially a great impact was noted in Kosova local elections, 2013,where media dedicated most of their time in political debates,advertisements and political parties programs.
  Fact 2.0: Media in Pristina have followed all elections held in Kosova.
  Fact 2.1: A great impact was noted in the Kosova local elections of 2013.
  Fact 2.2: Media dedicated most of their time in the Kosova local elections of 2013 to political debates, advertisements and political party programs.
Sentence 3: Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
  Fact 3.0: Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs.
  Fact 3.1: Serbian is the official language of Serbia.
  Fact 3.2: Serbian is co-official in the territory of Kosovo.
  Fact 3.3: Serbian is one of the three official languages of Bosnia and Herzegovina.
  Fact 3.4: Serbian is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population.
  Fact 3.5: Serbian is a recognized minority language in Croatia.
  Fact 3.6: Serbian is a recognized minority language in North Macedonia.
  Fact 3.7: Serbian is a recognized minority language in Romania.
  Fact 3.8: Serbian is a recognized minority language in Hungary.
  Fact 3.9: Serbian is a recognized minority language in Slovakia.
  Fact 3.10: Serbian is a recognized minority language in the Czech Republic.

Retrieved items:
<item 1>
Languages of Brazil
Portuguese is the official language of Brazil, and is widely spoken by most of population. Brazilian Sign Language is also an official language, minority
languages include indigenous languages, and languages of more recent European and Asian immigrants. The population speaks or signs approximately 210 languages,
of which 180 are indigenous. Less than forty thousand people actually speak any one of the indigenous languages in the Brazilian territory.
</item 1>

<item 2>
Josip Broz Tito
On 7 April 1963, the country changed its official name to the Socialist Federal Republic of Yugoslavia. Reforms encouraged private enterprise and greatly
relaxed restrictions on freedom of speech and religious expression. Tito subsequently went on a tour of the Americas. In Chile, two government ministers
resigned over his visit to that country. In the autumn of 1960 Tito met President Dwight D. Eisenhower at the United Nations General Assembly meeting. Tito and
Eisenhower discussed a range of issues from arms control to economic development. When Eisenhower remarked that Yugoslavia's neutralism was "neutral on his
side", Tito replied that neutralism did not imply passivity but meant "not taking sides".
</item 2>

<item 3>
Silence in Dreamland
Silence in Dreamland () is a 2013 Ecuador drama film directed by Tito Molina. It was selected as the Ecuadorian entry for the Best Foreign Language Film at the
87th Academy Awards, but was not nominated.
</item 3>

<item 4>
List of territorial entities where English is an official language
The following is a list of territories where English is an official language, that is, a language used in citizen interactions with government officials. In
2015, there were 54 sovereign states and 27 non-sovereign entities where English was an official language. Many country subdivisions have declared English an
official language at the local or regional level.
</item 4>

<item 5>
Czech language
The languages have not undergone the deliberate highlighting of minor linguistic differences in the name of nationalism as has occurred in the Bosnian, Serbian
and Croatian standards of Serbo-Croatian. However, most Slavic languages (including Czech) have been distanced in this way from Russian influences because of
widespread public resentment against the former Soviet Union (which occupied Czechoslovakia in 1968). Czech and Slovak form a dialect continuum, with great
similarity between neighboring Czech and Slovak dialects. (See "Dialects" below.)
</item 5>

<item 6>
Communications in Somalia
The Mogadishu-based Somali National Television is the principal national public service broadcaster. On March 18, 2011, the Ministry of Information of the
Transitional Federal Government began experimental broadcasts of the new TV channel. After a 20-year hiatus, the station was shortly thereafter officially
re-launched on April 4, 2011. SNTV broadcasts 24 hours a day, and can be viewed both within Somalia and abroad via terrestrial and satellite platforms.
</item 6>

<item 7>
Josip Broz Tito
Because of its neutrality, Yugoslavia would often be rare among Communist countries to have diplomatic relations with right-wing, anti-Communist governments.
For example, Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay. One notable exception to Yugoslavia's
neutral stance toward anti-communist countries was Chile under Pinochet; Yugoslavia was one of many countries which severed diplomatic relations with Chile
after Salvador Allende was overthrown. Yugoslavia also provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala
under Kjell Eugenio Laugerud García.
</item 7>

<item 8>
Serbian language
Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language
of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority
language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and
the Czech Republic.
</item 8>

<item 9>
Languages of Italy
There are approximately 34 living spoken languages and related dialects in Italy, most of which are indigenous evolutions of Vulgar Latin, and thus are
classified as Romance languages. Although they are sometimes referred to as regional languages, there is no uniformity within any Italian region, and speakers
from one locale within a region are typically very aware of features that distinguish their local language from the speech of other places nearby. The official
and most widely spoken language is Italian, a descendant of Tuscan.
</item 9>

<item 10>
Guinea-Bissau
Only 14% of the population speaks Portuguese, established as the official language in the colonial period. Almost half the population (44%) speaks Crioulo, a
Portuguese-based creole language, and the remainder speak a variety of native African languages. The main religions are African traditional religions and Islam;
there is a Christian (mostly Roman Catholic) minority. The country's per-capita gross domestic product is one of the lowest in the world.
</item 10>

<item 11>
Proof of Life
The Republic of Tecala, where most of Proof of Life is set, is a fictional South American country. Tecala has long been the scene of an internal conflict
between its government forces and the Liberation Army of Tecala (ELT). The ELT was originally a Marxist guerrilla group supported by the Soviet Union, but after
the Soviet Union's dissolution in 1991, the ELT's primary source of funding fell through, and they began kidnapping people for ransom to fund their operations.
A map seen in the film is that of Ecuador. The country's capital Quito was chosen along with the eastern jungle and the nearby city of Baños de Agua Santa in
the Ecuadorian Andes.
</item 11>

<item 12>
Miami
Miami is a major television production center, and the most important city in the U.S. for Spanish language media. Univisión, Telemundo and UniMÁS have their
headquarters in Miami, along with their production studios. The Telemundo Television Studios produces much of the original programming for Telemundo, such as
their telenovelas and talk shows. In 2011, 85% of Telemundo's original programming was filmed in Miami. Miami is also a major music recording center, with the
Sony Music Latin and Universal Music Latin Entertainment headquarters in the city, along with many other smaller record labels. The city also attracts many
artists for music video and film shootings.
</item 12>

<item 13>
Josip Broz Tito
Tito was interred in a mausoleum in Belgrade, which forms part of a memorial complex in the grounds of the Museum of Yugoslav History (formerly called "Museum
25 May" and "Museum of the Revolution"). The actual mausoleum is called House of Flowers (Kuća Cveća) and numerous people visit the place as a shrine to "better
times". The museum keeps the gifts Tito received during his presidency. The collection also includes original prints of Los Caprichos by Francisco Goya, and
many others. The Government of Serbia has planned to merge it into the Museum of the History of Serbia. At the time of his death, speculation began about
whether his successors could continue to hold Yugoslavia together. Ethnic divisions and conflict grew and eventually erupted in a series of Yugoslav wars a
decade after his death.
</item 13>

<item 14>
Madagascar
The High Constitutional Court observed in its decision that, in the absence of a language law, French still had the character of an official language.In the
Constitution of 2007, Malagasy remained the national language while official languages were reintroduced: Malagasy, French, and English. English was removed as
an official language from the constitution approved by voters in the November 2010 referendum. The outcome of the referendum, and its consequences for official
and national language policy, are not recognized by the political opposition, who cite lack of transparency and inclusiveness in the way the election was
organized by the High Transitional Authority.
</item 14>

<item 15>
Belgrade (film)
Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film directed by Boris Malagurski about Belgrade, the capital of Serbia.
The documentary film had its world premiere on 19 October 2013 at Sava Centar in Belgrade and was aired on Radio Television Serbia on 20 October 2014.
</item 15>

<item 16>
Si mis campos hablaran
Si mis campos hablaran is a 1947 Chilean film directed by José Bohr and starring Chela Bon. It was entered into the 1954 Cannes Film Festival.
</item 16>

<item 17>
Southern Europe
There are other language groupings in Southern Europe. Albanian is spoken in Albania, Kosovo, Macedoonia, and parts of Greece. Maltese is a Semitic language
that is the official language of Malta. The Basque language is spoken in the Basque Country, a region in northern Spain and southwestern France.
</item 17>

<item 18>
Communications in Somalia
There are a number of radio news agencies based in Somalia. Established during the colonial period, Radio Mogadishu initially broadcast news items in both
Somali and Italian. The station was modernized with Russian assistance following independence in 1960, and began offering home service in Somali, Amharic and
Oromo. After closing down operations in the early 1990s due to the civil war, the station was officially re-opened in the early 2000s by the Transitional
National Government. In the late 2000s, Radio Mogadishu also launched a complementary website of the same name, with news items in Somali, Arabic and English.
</item 18>

<item 19>
Switzerland
Switzerland has four official languages: principally German (63.5% total population share, with foreign residents, in 2013); French (22.5%) in the west; and
Italian (8.1%) in the south. The fourth official language, Romansh (0.5%), is a Romance language spoken locally in the southeastern trilingual canton of
Graubünden, and is designated by Article 4 of the Federal Constitution as a national language along with German, French, and Italian, and in Article 70 as an
official language if the authorities communicate with persons who speak Romansh. However, federal laws and other official acts do not need to be decreed in
Romansh.
</item 19>

<item 20>
List of territorial entities where German is an official language
Country Population 2014 / 2015 Speakers Notes (native) (second) Germany 81,083,600 74,430,000 (91.8%) 5,600,000 (6.9%) Sole nationwide official language Belgium
11,245,629 73,000 (0.6%) 2,472,746 (22%) De jure nationwide co-official language (majority language only in German speaking community) Austria 8,602,112
7,999,964 (93%) 516,000 (6%) De jure sole nationwide official language Switzerland 8,256,000 5,329,393 (64.6%) 395,000 (5%) Co-official language at federal
level; de jure sole official language in 17, co-official in 4 cantons (out of 26) Luxembourg 562,958 11,000 (2%) 380,000 (67.5%) De jure nationwide co-official
language Liechtenstein 37,370 32,075 (85.8%) 5,200 (13.
</item 20>
=== END ITEM id=94c01638e54ba38c ===
