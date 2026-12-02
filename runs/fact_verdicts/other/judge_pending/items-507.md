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

This file has 4 items.

=== ITEM id=525876210c2bda1e ===
Gold sentences and facts:
Sentence 0: India and Pakistan acquired independence in 1947 , but Governors - General continued to be appointed over each nation until republican constitutions were written . Louis Mountbatten , 1st Earl Mountbatten of Burma remained Governor - General of India for some time after independence , but the two nations were otherwise headed by native Governors - General . India became a secular republic in 1950 ; Pakistan became an Islamic one in 1956 .
  Fact 0.0: India and Pakistan gained independence in 1947.
  Fact 0.1: Governors-General continued to be appointed over each nation after 1947 until republican constitutions were written.
  Fact 0.2: Louis Mountbatten, 1st Earl Mountbatten of Burma, remained Governor-General of India for some time after independence.
  Fact 0.3: The two nations were otherwise headed by native Governors-General.
  Fact 0.4: India became a secular republic in 1950.
  Fact 0.5: Pakistan became an Islamic republic in 1956.

Retrieved items:
<item 1>
Governor-General of India
The Chamber of Princes was an institution established in 1920 by a Royal Proclamation of King - Emperor George V to provide a forum in which the princely rulers
could voice their needs and aspirations to the government . The chamber usually met only once a year , with the Viceroy presiding , but it appointed a Standing
Committee , which met more often . Upon independence in August 1947 , the title of Viceroy was abolished . The representative of the British Sovereign became
known once again as the Governor - General . C. Rajagopalachari became the only Indian Governor - General . However , once India acquired independence , the
Governor - General 's role became almost entirely ceremonial , with power being exercised on a day - to - day basis by the Indian cabinet . After the nation
became a republic in 1950 , the President of India continued to perform the same functions .
</item 1>

<item 2>
Governor-General of India
When at sea , only the Viceroy flew the flag from the mainmast , while other officials flew it from the foremast . From 1947 to 1950 , the Governor - General of
India used a dark blue flag bearing the royal crest ( a lion standing on the Crown ) , beneath which was the word ' India ' in gold majuscules . The same design
is still used by many other Commonwealth Realm Governors - General . This last flag was the personal flag of the Governor - General only . Residence ( edit )
Government House served as the Governor - General 's residence during most of the nineteenth century . The Governor - General of Fort William resided in
Belvedere House , Calcutta , until the early nineteenth century , when Government House was constructed . In 1854 , the Lieutenant Governor of Bengal took up
residence there . Now , the Belvedere Estate houses the National Library of India . Lord Wellesley , who is reputed to have said that ' India should be governed
from a palace , not from a country house ' , constructed a grand mansion , known as Government House , between 1799 and 1803 .
</item 2>

<item 3>
Governor-General of India
Most Governors - General and Viceroys were peers . Frequently , a Viceroy who was already a peer would be granted a peerage of higher rank , as with the
granting of a marquessate to Lord Reading and an earldom and later a marquessate to Freeman Freeman - Thomas . Of those Viceroys who were not peers , Sir John
Shore was a baronet , and Lord William Bentinck was entitled to the courtesy title ' Lord ' because he was the son of a Duke . Only the first and last Governors
- General -- Warren Hastings and Chakravarti Rajagopalachari -- as well as some provisional Governors - General , had no honorific titles at all . Flag ( edit )
Flag of the Governor General of India ( 1947 -- 50 ) From around 1885 , the Viceroy of India was allowed to fly a Union Flag augmented in the centre with the '
Star of India ' surmounted by a Crown . This flag was not the Viceroy 's personal flag ; it was also used by Governors , Lieutenant Governors , Chief
Commissioners and other British officers in India .
</item 3>

<item 4>
Governor-General of India
He was referred to as ' His Excellency ' and addressed as ' Your Excellency ' . From 1858 to 1947 , the Governor - General was known as the Viceroy of India (
from the French roi , meaning ' king ' ) , and wives of Viceroys were known as Vicereines ( from the French reine , meaning ' queen ' ) . The Vicereine was
referred to as ' Her Excellency ' and was also addressed as ' Your Excellency ' . Neither title was employed while the Sovereign was in India . However , the
only reigning British Sovereign to visit India during the period of British rule was King George V , who accompanied by his consort Queen Mary attended the
Delhi Durbar in 1911 . When the Order of the Star of India was founded in 1861 , the Viceroy was made its Grand Master ex officio . The Viceroy was also made
the ex officio Grand Master of the Order of the Indian Empire upon its foundation in 1877 . Most Governors - General and Viceroys were peers .
</item 4>

<item 5>
Governor-General of India
The Government of India Act 1833 converted the title into `` Governor - General of India . '' The title `` Viceroy and Governor - General '' was first used in
the queen 's proclamation appointing Viscount Canning in 1858 . It was never conferred by an act of parliament , but was used in warrants of precedence and in
the statutes of knightly orders . In usage , `` viceroy '' is employed where the governor - general 's position as the monarch 's representative is in view .
The viceregal title was not used when the sovereign was present in India . It was meant to indicate new responsibilities , especially ritualistic ones , but it
conferred no new statutory authority . The governor - general regularly used the title in communications with the Imperial Legislative Council , but all
legislation was made only in the name of the Governor - General - in - Council ( or the Government of India ) . The Governor - General was styled Excellency and
enjoyed precedence over all other government officials in India . He was referred to as ' His Excellency ' and addressed as ' Your Excellency ' .
</item 5>

<item 6>
Governor-General of India
Council ( edit ) Main articles : Council of India and Viceroy 's Executive Council The Viceregal Lodge in Simla , built in 1888 , was the summer residence of
the Viceroy of India Viceregal Lodge , Delhi , where Viceroy Lord Hardinge stayed ( 1912 -- 31 ) , now the main building of the University of Delhi The Governor
- General was always advised by a Council on the exercise of his legislative and executive powers . The Governor - General , while exercising many functions ,
was referred to as the `` Governor - General in Council . '' The Regulating Act 1773 provided for the election of four counsellors by the East India Company 's
Court of Directors . The Governor - General had a vote along with the counsellors , but he also had an additional vote to break ties . The decision of the
Council was binding on the Governor - General . In 1784 , the Council was reduced to three members ; the Governor - General continued to have both an ordinary
vote and a casting vote . In 1786 , the power of the Governor - General was increased even further , as Council decisions ceased to be binding .
</item 6>

<item 7>
Governor-General of India
The first Governor - General of British India was Warren Hastings , and the first Governor - General of independent India was Louis Mountbatten . Contents (
hide ) 1 History 2 Functions 3 Council 4 Style and title 5 Flag 6 Residence 7 Insignia 8 See also 9 References 10 Further reading History ( edit ) Warren
Hastings , the first Governor - General of Fort William from 1773 to 1785 . Many parts of the Indian subcontinent were governed by the East India Company ,
which nominally acted as the agent of the Mughal Emperor . In 1773 , motivated by corruption in the Company , the British government assumed partial control
over the governance of India with the passage of the Regulating Act of 1773 . A Governor - General and Supreme Council of Bengal were appointed to rule over the
Presidency of Fort William in Bengal . The first Governor - General and Council were named in the Act . The Charter Act 1833 replaced the Governor - General and
Council of Fort William with the Governor - General and Council of India .
</item 7>

<item 8>
Governor-General of India
Throughout the British administration , Governors - General retreated to the Viceregal Lodge ( Rashtrapati Niwas ) at Shimla each summer to escape the heat ,
and the government of India moved with them . The Viceregal Lodge now houses the Indian Institute of Advanced Study . Insignia ( edit ) See also : Star of India
( flag ) Badge of the Governor - General ( 1885 -- 1947 ) Standard of the Governor - General ( 1885 -- 1947 ) Standard of the Governor - General ( 1947 -- 50 )
See also ( edit ) India portal Pakistan portal United Kingdom portal Politics portal List of governors - general of India Commander - in - Chief , India British
Empire Emperor of India Indian independence movement Council of India British Raj Secretary of State for India India Office Indian Civil Service Partition of
India History of Bangladesh History of India History of Pakistan References ( edit ) Jump up ^ The term British India is mistakenly used to mean the same as the
British Indian Empire , which included both the provinces and the Native States . Jump up ^ `` Imperial Impressions '' . Hindustan Times . 20 July 2011 .
</item 8>

<item 9>
Governor-General of India
The five individuals appointed by the Sovereign or the Indian Secretary headed the executive departments , while those appointed by the Viceroy debated and
voted on legislation . In 1919 , an Indian legislature , consisting of a Council of State and a Legislative Assembly , took over the legislative functions of
the Viceroy 's Council . The Viceroy nonetheless retained significant power over legislation . He could authorise the expenditure of money without the
Legislature 's consent for `` ecclesiastical , political ( and ) defense '' purposes , and for any purpose during `` emergencies . '' He was permitted to veto ,
or even stop debate on , any bill . If he recommended the passage of a bill , but only one chamber cooperated , he could declare the bill passed over the
objections of the other chamber . The Legislature had no authority over foreign affairs and defence . The President of the Council of State was appointed by the
Viceroy ; the Legislative Assembly elected its President , but the election required the Viceroy 's approval . Style and title ( edit ) Until 1833 , the title
of the position was `` Governor - General of Bengal '' .
</item 9>

<item 10>
Governor-General of India
The Act also granted legislative powers to the Governor - General and Council . After 1858 , the Governor - General ( now usually known as the Viceroy )
functioned as the chief administrator of India and as the Sovereign 's representative . India was divided into numerous provinces , each under the head of a
Governor , Lieutenant Governor or Chief Commissioner or Administrator . Governors were appointed by the British Government , to whom they were directly
responsible ; Lieutenant Governors , Chief Commissioners , and Administrators , however , were appointed by and were subordinate to the Viceroy . The Viceroy
also oversaw the most powerful princely rulers : the Nizam of Hyderabad , the Maharaja of Mysore , the Maharaja ( Scindia ) of Gwalior , the Maharaja of Jammu
and Kashmir and the Gaekwad ( Gaekwar ) Maharaja of Baroda . The remaining princely rulers were overseen either by the Rajputana Agency and Central India Agency
, which were headed by representatives of the Viceroy , or by provincial authorities .
</item 10>

<item 11>
Governor-General of India
Hindustan Times . 20 July 2011 . Archived from the original on 17 July 2012 . Jump up ^ Queen Victoria 's Proclamation Jump up ^ H. Verney Lovett , `` The
Indian Governments , 1858 -- 1918 '' , The Cambridge History of the British Empire , Volume V : The Indian Empire , 1858 -- 1918 ( Cambridge University Press ,
1932 ) , p. 226 . Jump up ^ Arnold P. Kaminsky , The India Office , 1880 -- 1910 ( Greenwood Press , 1986 ) , p. 126 . Association of Commonwealth Archivists
and Record Managers ( 1999 ) `` Government Buildings -- India '' Forrest , G.W.
</item 11>

<item 12>
Governor-General of India
, CIE , ( editor ) ( 1910 ) Selections from the State Papers of the Governors - General of India ; Warren Hastings ( 2 vols ) , Oxford : Blackwell 's
Encyclopædia Britannica ( `` British Empire '' and `` Viceroy '' ) , London : Cambridge University Press , 1911 , 11th edition , James , Lawrence ( 1997 ) Raj :
the Making and Unmaking of British India London : Little , Brown & Company ISBN 0 - 316 - 64072 - 7 Keith , A.B. ( editor ) ( 1922 ) Speeches and Documents on
Indian Policy , 1750 -- 1921 , London : Oxford University Press Oldenburg , P. ( 2004 ) . `` India . '' Microsoft Encarta Online Encyclopedia . ( Archived 2009
- 10 - 31 ) mountbattenofburma.com -- Tribute & Memorial website to Louis , 1st Earl Mountbatten of Burma Further Reading ( edit ) Wikimedia Commons has media
related to Governors - General of India . Arnold , Sir Edwin ( 1865 ) .
</item 12>

<item 13>
Governor-General of India
The Charter Act 1833 made further changes to the structure of the Council . The Act was the first law to distinguish between the executive and legislative
responsibilities of the Governor - General . As provided under the Act , there were to be four members of the Council elected by the Court of Directors . The
first three members were permitted to participate on all occasions , but the fourth member was only allowed to sit and vote when legislation was being debated .
In 1858 , the Court of Directors ceased to have the power to elect members of the Council . Instead , the one member who had a vote only on legislative
questions came to be appointed by the Sovereign , and the other three members by the Secretary of State for India . The Indian Councils Act 1861 made several
changes to the Council 's composition . Three members were to be appointed by the Secretary of State for India , and two by the Sovereign . ( The power to
appoint all five members passed to the Crown in 1869 ) . The Viceroy was empowered to appoint an additional six to twelve members ( changed to ten to sixteen in
1892 , and to sixty in 1909 ) .
</item 13>

<item 14>
Governor-General of India
The power to elect the Governor - General was retained by the Court of Directors , but the choice became subject to the Sovereign 's approval . After the Indian
Rebellion of 1857 , the East India Company 's territories in India were put under the direct control of the Sovereign . The Government of India Act 1858 vested
the power to appoint the Governor - General in the Sovereign . The Governor - General , in turn , had the power to appoint all lieutenant governors in India ,
subject to the Sovereign 's approval . India and Pakistan acquired independence in 1947 , but Governors - General continued to be appointed over each nation
until republican constitutions were written . Louis Mountbatten , 1st Earl Mountbatten of Burma remained Governor - General of India for some time after
independence , but the two nations were otherwise headed by native Governors - General . India became a secular republic in 1950 ; Pakistan became an Islamic
one in 1956 . Functions ( edit ) Lord Curzon in his robes as Viceroy of India , a post he held from 1899 to 1905 .
</item 14>

<item 15>
Governor-General of India
Governor - General of India - Wikipedia Governor - General of India Jump to : navigation , search This article is about the position of Governor - General of
India . For individual Governor - Generals , see List of governors - general of India . Viceroy and Governor - General of India Standard of the Governor -
General Louis Mountbatten , the last Viceroy of India & the first Governor - General during the dominion period Style His Excellency Residence Viceroy 's House
Appointer East India Company ( to 1858 ) Monarch of India ( from 1858 ) Formation 20 October 1774 First holder Warren Hastings Final holder Chakravarthi
Rajagopalachari Abolished 26 January 1950 The Governor - General of India ( or , from 1858 to 1947 , officially the Viceroy and Governor - General of India ,
commonly shortened to Viceroy of India ) was originally the head of the British administration in India and , later , after Indian independence in 1947 , the
representative of the Indian head of state . The office was created in 1773 , with the title of Governor - General of the Presidency of Fort William .
</item 15>

<item 16>
Governor-General of India
Lord Mountbatten addressing the Chamber of Princes as Crown Representative in the 1940s The Governor - General originally had power only over the Presidency of
Fort William in Bengal . The Regulating Act , however , granted them additional powers relating to foreign affairs and defence . The other Presidencies of the
East India Company ( Madras , Bombay and Bencoolen ) were not allowed to declare war on or make peace with an Indian prince without receiving the prior approval
of the Governor - General and Council of Fort William . The powers of the Governor - General , in respect of foreign affairs , were increased by the India Act
1784 . The Act provided that the other Governors under the East India Company could not declare war , make peace or conclude a treaty with an Indian prince
unless expressly directed to do so by the Governor - General or by the Company 's Court of Directors . While the Governor - General thus became the controller
of foreign policy in India , he was not the explicit head of British India . That status came only with the Charter Act 1833 , which granted him ``
superintendence , direction and control of the whole civil and military Government '' of all of British India .
</item 16>

<item 17>
Governor-General of India
The officer had direct control only over Fort William , but supervised other British East India Company officials in India . Complete authority over all of
British India was granted in 1833 , and the official came to be known as the `` Governor - General of India '' . In 1858 , the territories of the East India
Company came under the direct control of the British government ; see British Raj . The governor - general ( now also the viceroy ) headed the central
government of India , which administered the provinces of British India , including the Punjab , Bengal , Bombay , Madras , the United Provinces , and others .
However , much of India was not ruled directly by the British government ; outside the provinces of British India , there were hundreds of nominally sovereign
princely states or `` native states '' , whose relationship was not with the British government , but directly with the monarch . To reflect the governor -
general 's role as the representative of the monarch to the feudal rulers of the princely states , from 1858 the term Viceroy and Governor - General of India (
known in short as the Viceroy of India ) was applied to him .
</item 17>

<item 18>
Governor-General of India
Pp. 298 , ISBN 978 - 0 - 14 - 013836 - 8 . Governors - General of India Governors of the Presidency of Fort William ( 1774 -- 1833 ) Hastings Macpherson
Cornwallis Shore Clarke Mornington Cornwallis Barlow Minto Moira Adam Amherst Bayley Bentinck .
</item 18>

<item 19>
Governor-General of India
Governors - General of India ( 1833 -- 1858 ) Bentinck Metcalfe Auckland Ellenborough Bird Hardinge Dalhousie Canning Governors - General and Viceroys of India
( 1858 -- 1947 ) Canning Elgin Napier Denison Lawrence Mayo Strachey Napier Northbrook Lytton Ripon Dufferin Lansdowne Elgin Curzon Minto Penshurst Chelmsford
Reading Irwin Willingdon Wavell Mountbatten Governors - General of the Union of India ( 1947 -- 1950 ) Mountbatten Rajagopalachari Representatives of the
monarch in Commonwealth realms and Dominions National Counsellors of State United Kingdom Governors - general Antigua and Barbuda Australia Bahamas Barbados
Belize Canada Grenada Jamaica New Zealand Papua New Guinea Saint Kitts and Nevis Saint Lucia Saint Vincent and the Grenadines Solomon Islands Tuvalu
Sub-national Australia Governors New South Wales Queensland South Australia Tasmania Victoria Western Australia Administrator Northern Territory Canada
Lieutenant governors Alberta British Columbia Manitoba New Brunswick Newfoundland Nova Scotia Ontario Prince Edward Island Quebec Saskatchewan Realm of New
Zealand Governor - general Niue , New Zealand Queen 's Representative Cook Islands Administrator Tokelau United Kingdom Lords lieutenant England ,
</item 19>

<item 20>
Governor-General of India
The title of viceroy was abandoned when British India split into the two independent dominions of India and Pakistan , but the office of governor - general
continued to exist in each country separately -- until they adopted republican constitutions in 1950 and 1956 , respectively . Until 1858 , the governor -
general was selected by the Court of Directors of the East India Company , to whom he was responsible . Thereafter , he was appointed by the sovereign on the
advice of the British government ; the Secretary of State for India , a member of the UK Cabinet , was responsible for instructing him on the exercise of his
powers . After 1947 , the sovereign continued to appoint the governor - general , but did so on the advice of the Indian government . Governors - General served
at the pleasure of the sovereign , though the practice was to have them serve five - year terms . Governors - General could have their commission rescinded ;
and if one was removed , or left , a provisional governor - general was sometimes appointed until a new holder of the office could be chosen .
</item 20>
=== END ITEM id=525876210c2bda1e ===

=== ITEM id=8d28f0f0445dc6b4 ===
Gold sentences and facts:
Sentence 0: The Sentencing Reform Act , part of the Comprehensive Crime Control Act of 1984 , was a U.S. federal statute intended to increase consistency in United States federal sentencing . It established the United States Sentencing Commission . It also abolished federal parole , except for persons convicted under federal law before November 1 , 1987 , persons convicted under District of Columbia law , `` transfer treaty '' inmates , persons who violated military law who are in federal civilian prisons , and persons who are defendants in state cases and who are under the U.S. Marshals Service Witness Protection Program .
  Fact 0.0: The Sentencing Reform Act was part of the Comprehensive Crime Control Act of 1984.
  Fact 0.1: The Sentencing Reform Act was a U.S. federal statute.
  Fact 0.2: The Sentencing Reform Act was intended to increase consistency in United States federal sentencing.
  Fact 0.3: The Sentencing Reform Act established the United States Sentencing Commission.
  Fact 0.4: The Sentencing Reform Act abolished federal parole.
  Fact 0.5: The abolition of federal parole did not apply to persons convicted under federal law before November 1, 1987.
  Fact 0.6: The abolition of federal parole did not apply to persons convicted under District of Columbia law.
  Fact 0.7: The abolition of federal parole did not apply to transfer treaty inmates.
  Fact 0.8: The abolition of federal parole did not apply to persons who violated military law who are in federal civilian prisons.
  Fact 0.9: The abolition of federal parole did not apply to persons who are defendants in state cases and who are under the U.S. Marshals Service Witness Protection Program.

Retrieved items:
<item 1>
The references discuss the U.S. Bill of Rights, especially the Fourth through Eighth Amendments, including the exclusionary rule, criminal procedure, jury
trials, and cruel and unusual punishment. Sources include encyclopedias and a 2013 Congressional analysis of Supreme Court decisions.
</item 1>

<item 2>
Sentencing Reform Act
Sentencing Reform Act - Wikipedia Sentencing Reform Act Jump to : navigation , search The Sentencing Reform Act , part of the Comprehensive Crime Control Act of
1984 , was a U.S. federal statute intended to increase consistency in United States federal sentencing . It established the United States Sentencing Commission
. It also abolished federal parole , except for persons convicted under federal law before November 1 , 1987 , persons convicted under District of Columbia law
, `` transfer treaty '' inmates , persons who violated military law who are in federal civilian prisons , and persons who are defendants in state cases and who
are under the U.S. Marshals Service Witness Protection Program . The act was passed by large majorities in both houses of Congress . References ( edit ) Jump up
^ `` An Overview of the United States Sentencing Commission '' ( PDF ) . United States Sentencing Commission . United States Sentencing Commission . Retrieved 9
August 2011 . Jump up ^ Barry L. Johnson . `` Sentencing Reform Act ( 1984 ) '' . eNotes . Retrieved 9 August 2011 .
</item 2>

<item 3>
On September 16, 1974, President Gerald Ford issued Proclamation 4313, creating a conditional amnesty program for Vietnam-era draft evaders who had fled abroad
and military deserters. Participants had to reaffirm loyalty to the United States and complete public service or additional military service, depending on their
prior service. A Clemency Board reviewed cases and recommended pardons and changes to discharge status; full pardons for draft evaders came under President
Carter. Ford initially retained Nixon’s Cabinet, but
</item 3>

<item 4>
In Season 11’s “Unstable,” Jack McCoy assigns Executive ADA Sonya Paxton to reform the “he-said, she-said” unit after numerous convictions are overturned. In
episode four, Paxton is sent to drug rehabilitation after appearing drunk in court. In “Confidential,” Cabot refuses Stabler’s request to drop charges against
an attorney who violated privilege, saying it is too late and McCoy would not permit it. After Cabot offers no rebuttal, Judge Donnelly grants
</item 4>

<item 5>
Australia has abolished capital punishment nationwide. Queensland abolished it in 1922; Tasmania in 1968; the Commonwealth, ACT and Northern Territory in 1973;
Victoria in 1975; South Australia in 1976; Western Australia in 1984; and NSW abolished it for murder in 1955 and all crimes in 1985. Federal law barred states
and territories from restoring it in 2010. Ronald Ryan, hanged in Victoria in 1967, was the last
</item 5>

<item 6>
The references document UK corporation tax law and reform, including Finance Acts from 1965 onward, the 1988 Income and Corporation Taxes Act, the 1992 Taxation
of Chargeable Gains Act, and the 2001 Capital Allowances Act. From 1998, legislation was consolidated into these acts. HMRC, the Inland Revenue, and HM Treasury
published reform consultations in 2002 and 2003 and a technical note in 2004.
</item 6>

<item 7>
United States Bill of Rights
The most frequently litigated clause of the amendment is the last , which forbids cruel and unusual punishment . This clause was only occasionally applied by
the Supreme Court prior to the 1970s , generally in cases dealing with means of execution . In Furman v. Georgia ( 1972 ) , some members of the Court found
capital punishment itself in violation of the amendment , arguing that the clause could reflect `` evolving standards of decency '' as public opinion changed ;
others found certain practices in capital trials to be unacceptably arbitrary , resulting in a majority decision that effectively halted executions in the
United States for several years . Executions resumed following Gregg v. Georgia ( 1976 ) , which found capital punishment to be constitutional if the jury was
directed by concrete sentencing guidelines . The Court has also found that some poor prison conditions constitute cruel and unusual punishment , as in Estelle
v. Gamble ( 1976 ) and Brown v. Plata ( 2011 ) . Ninth Amendment Main article : Ninth Amendment to the United States Constitution The enumeration in the
Constitution , of certain rights , shall not be construed to deny or disparage others retained by the people .
</item 7>

<item 8>
In December 1983, General Buhari seized power, denounced civilian-era corruption and launched anti-corruption programs, but federal looting continued. His
tribunals imposed lengthy sentences on opposition figures while former president Shagari escaped punishment, reflecting a wider pattern of impunity for rulers.
In 1985, General Babangida took power, accused his predecessors of corruption and human-rights abuses, and promised reform and a return to democracy by 1990.
Nigeria was also burdened by massive
</item 8>

<item 9>
Mapp v. Ohio
employees , and patients New Jersey v. T.L.O. ( 1985 ) O'Connor v. Ortega ( 1987 ) Skinner v. Railway Labor Executives Ass'n ( 1989 ) National Treasury
Employees Union v. Von Raab ( 1989 ) Vernonia School District 47J v. Acton ( 1995 ) Chandler v. Miller ( 1997 ) Ferguson v. City of Charleston ( 2001 ) Board of
Education v. Earls ( 2002 ) Safford Unified School District v. Redding ( 2009 ) City of Ontario v. Quon ( 2010 ) `` Special needs '' searches : Property of
probationers and parolees Griffin v. Wisconsin ( 1987 ) United States v. Knights ( 2001 ) Samson v. California ( 2006 ) Administrative inspections Frank v.
Maryland ( 1959 ) Camara v. Municipal Court ( 1967 ) See v. City of Seattle ( 1967 ) Marshall v. Barlow 's , Inc. ( 1978 ) Donovan v. Dewey ( 1980 ) New York v.
Burger ( 1983 ) Michigan v.
</item 9>

<item 10>
The references cover Scotland’s justices of the peace and justice of the peace courts, citing the District Courts (Scotland) Act 1975, Civic Government
(Scotland) Act 1982, and Criminal Proceedings etc. (Reform) (Scotland) Act 2007. They also link to Scottish Judiciary guidance on justices of the peace and
Scottish Government information about criminal court cases.
</item 10>

<item 11>
The 2014 Act abolished Scotland’s office of stipendiary magistrate. From 1 April, part-time stipendiary magistrates became part-time summary sheriffs: J Kevin
Duffy, Colin Dunipace, J Euan Edment, Sukhwinder Gill, David Griffiths and Diana McConnell. The excerpt also lists references on justice of the peace systems in
Ireland, Northern Ireland and the United States.
</item 11>

<item 12>
Capital punishment in Australia
The last sentence of death in Western Australia ( indeed anywhere in Australia ) was passed in 1984 , but the female killer ( Brenda Hodge ) in question had her
sentence commuted to imprisonment for life , as was customary by this stage . Capital punishment was formally removed from the statutes of the state with the
passage of the Acts Amendment ( Abolition of Capital Punishment ) Act 1984 . South Australia ( edit ) The Adelaide Gaol was the site of forty - four hangings ,
from Joseph Stagg on 18 November 1840 to Glen Sabre Valance , murderer and rapist , on 24 November 1964 and three executions also occurred at Mount Gambier Gaol
. Two Ngarrindjeri men were controversially executed by hanging along the Coorong on 22 August 1840 , after a drumhead court - martial conducted by Police
Commissioner O'Halloran on the orders of Governor George Gawler . The men were found to be guilty of murdering the twenty - five survivors of the shipwreck
Maria a few months before .
</item 12>

<item 13>
Before 1971, fundamental rights were considered unamendable. The 24th Amendment added Article 13(4), allowing Parliament to amend Part III under Article 368. In
1973, the Supreme Court upheld the amendment but ruled that Parliament cannot alter the Constitution’s basic structure, including its foundation in individual
dignity and freedom.
</item 13>

<item 14>
Sentencing Reform Act
This United States federal legislation article is a stub . You can help Wikipedia by expanding it . Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Sentencing_Reform_Act&oldid=813388767 '' Categories : United States federal criminal legislation Penal system in the
United States United States sentencing law 1984 in law 1984 in the United States United States federal legislation stubs Hidden categories : Use dmy dates from
August 2011 All stub articles Talk About Wikipedia Add links This page was last edited on 3 December 2017 , at 12 : 21 . About Wikipedia
</item 14>

<item 15>
California Highway Patrol
Of the incident , Ronald Reagan , who was governor of California at the time , said the following words : `` If anything worthwhile comes of this tragedy , it
should be the realization by every citizen that often the only thing that stands between them and losing everything they hold dear ... is the man wearing a
badge . '' An emotionally charged follow - up investigation followed the incident , but eventually led to a complete revision of procedures during high - risk
and felony stops . Firearms procedures have also changed fundamentally due to this incident , and physical methods of arrest have been improved . The police
baton and pepper spray have been added to the officer 's arsenal , with more in ‐ depth training in their use . The 25th anniversary of the Newhall Incident was
observed on April 6 , 1995 , at the present Newhall Area office , where a brick memorial pays tribute to Officers James Pence ( 6885 ) , Roger Gore ( 6547 ) ,
Walt Frago ( 6520 ) and George Alleyn ( 6290 ) .
</item 15>

<item 16>
National Flood Insurance Program
The CBRA enacted a set of maps depicting the John H. Chafee Coastal Barrier Resources System ( CBRS ) in which federal flood insurance is unavailable for new or
significantly improved structures . The National Flood Insurance Reform Act of 1994 codified the Community Rating System ( an incentive program that encourages
communities to exceed the minimal federal requirements for development within floodplains ) within the NFIP . The program was further amended by the Flood
Insurance Reform Act of 2004 , with the goal of reducing `` losses to properties for which repetitive flood insurance claim payments have been made . '' The
Biggert -- Waters Flood Insurance Reform Act of 2012 ( Biggert - Waters ) modified the NFIP . At the conclusion of 2011 , as Congress passed Biggert - Waters ,
the NFIP cumulative debt was over $17 billion . A core principle of Biggert - Waters was to change the NFIP premiums to match actuarial risk - based premiums
that better reflected the expected losses and real risk of flooding . These changes included removing discounts to many policies which were being sold below
actual actuarial risk targets and eliminating `` grandfathering '' of older rates .
</item 16>

<item 17>
Sentencing Reform Act
eNotes . Retrieved 9 August 2011 . Jump up ^ `` FREQUENTLY ASKED QUESTIONS ABOUT THE LACK OF PAROLE FOR FEDERAL PRISONERS '' ( Archive ) . Families Against
Mandatory Minimums . p. 2 / 4 . Retrieved on December 13 , 2015 . Jump up ^ Stith , Kate ; Koh , Steve Y. ( 1993 ) . `` The Politics of Sentencing Reform : The
Legislative History of the Federal Sentencing Guidelines '' . Faculty Scholarship Series . Yale Law School . Retrieved 9 August 2011 . This United States
federal legislation article is a stub . You can help Wikipedia by expanding it .
</item 17>

<item 18>
Whistleblower Protection Act
Legislative history Introduced in the Senate as S. 20 by Carl Levin ( D -- MI ) on January 25 , 1989 Passed the Senate on March 16 , 1989 ( 97 - 0 , Roll call
vote 24 , via Senate.gov ) Passed the House on March 21 , 1989 ( Agreed voice vote ) Signed into law by President George H.W. Bush on April 10 , 1989 The
Whistleblower Protection Act of 1989 , Pub. L. 101 - 12 as amended , is a United States federal law that protects federal whistleblowers who work for the
government and report agency misconduct . A federal agency violates the Whistleblower Protection Act if agency authorities take ( or threaten to take )
retaliatory personnel action against any employee or applicant because of disclosure of information by that employee or applicant . Whistleblowers may file
complaints that they believe reasonably evidences a violation of a law , rule or regulation ; gross mismanagement ; gross waste of funds ; an abuse of authority
; or a substantial and specific danger to public health or safety .
</item 18>

<item 19>
United States Bill of Rights
194 . ^ Jump up to : Krantz , Sheldon ( 1986 ) . `` Cruel and Unusual Punishment '' . Encyclopedia of the American Constitution . -- via HighBeam Research (
subscription required ) . Retrieved July 16 , 2013 . Jump up ^ `` U * X * L Encyclopedia of U.S. History '' . UXL Encyclopedia of American History . January 1 ,
2009 . Retrieved July 15 , 2013 . ^ Jump up to : Weisberg , Robert ( 1986 ) . `` Capital Punishment '' . Encyclopedia of the American Constitution . -- via
HighBeam Research ( subscription required ) . Retrieved July 16 , 2013 . Jump up ^ `` The Constitution of the United States of America : Analysis and
Interpretation , Centennial Edition , Interim Edition : Alalysis of Cases Decided by the Supreme Court of the United States to June 26 , 2013 '' ( PDF ) .
Washington , DC : U.S. Government Printing Office . 2013 . pp. 1738 -- 39 .
</item 19>

<item 20>
The Senate Judiciary Subcommittee on Antitrust, Competition Policy and Consumer Rights oversees federal competition policy and enforcement, including the
Sherman, Clayton, and FTC Acts. In the 115th Congress, Mike Lee chaired it and Amy Klobuchar was ranking member. The 1984 Sentencing Reform Act established the
U.S. Sentencing Commission and largely ended federal parole, with exceptions. A separate article describes federal statutes: Congress has enacted over 20,000
since 1789; laws are published in the
</item 20>
=== END ITEM id=8d28f0f0445dc6b4 ===

=== ITEM id=f637165bb7104e2c ===
Gold sentences and facts:
Sentence 0:  The station is owned by Gray Television, as part of a duopoly with CBS affiliate KWCH-DT (channel 12); Gray also operates Univision affiliate KDCU-DT (channel 31) under a joint sales agreement with owner Entravision Communications Corporation.
  Fact 0.0: The station is owned by Gray Television.
  Fact 0.1: The station is part of a duopoly with CBS affiliate KWCH-DT (channel 12).
  Fact 0.2: Gray Television also operates Univision affiliate KDCU-DT (channel 31).
  Fact 0.3: Gray Television operates KDCU-DT under a joint sales agreement with its owner, Entravision Communications Corporation.
Sentence 1: KWCH-DT, virtual channel 12 (UHF digital channel 19), is a CBS-affiliated television station serving Wichita, Kansas, United States that is licensed to Hutchinson.
  Fact 1.0: KWCH-DT is virtual channel 12.
  Fact 1.1: KWCH-DT broadcasts on UHF digital channel 19.
  Fact 1.2: KWCH-DT is a CBS-affiliated television station.
  Fact 1.3: KWCH-DT serves Wichita, Kansas, United States.
  Fact 1.4: KWCH-DT is licensed to Hutchinson.

Retrieved items:
<item 1>
- **KHSL-TV:** CBS station serving Chico and Redding, California; Heartland Media-owned, paired with NBC affiliate KNVN, and based in Chico.
- **WXMK:** Hot Adult Contemporary station, 105.9 FM, serving Brunswick, Georgia; owned by Golden Isles Broadcasting.
- **WLMR:** Religious-format AM station serving Chattanooga, Tennessee; owned by Wilkins Communications, with USA Radio Network programming. Formerly country
and an early talk-radio station.
-
</item 1>

<item 2>
KSCW-DT
KSCW-DT, virtual channel 33 (VHF digital channel 12), is a CW-affiliated television station licensed to Wichita, Kansas, United States.

 The station is owned by Gray Television, as part of a duopoly with CBS affiliate KWCH-DT (channel 12); Gray also operates Univision affiliate KDCU-DT (channel
31) under a joint sales agreement with owner Entravision Communications Corporation.

 KSCW and KWCH share studio facilities and KDCU's master control operations are located on East 37th Street North in northeastern Wichita; KSCW maintains
transmitter facilities located in rural northeastern Reno County (due south of Buhler).
</item 2>

<item 3>
Spectrum News Buffalo
Spectrum News Buffalo (formerly Time Warner Cable News Buffalo) is an American cable news television channel that is owned by Charter Communications, as an
affiliate of its Spectrum News slate of regional news channels.

 The channel provides 24-hour rolling news coverage focused primarily on the Buffalo metropolitan area and Western New York.

 The channel is carried on Time Warner Cable systems throughout Western New York on channel 9; it is also carried on TWC's Rochester system on digital channel
1277.

 A modified feed of the channel, "Cable 8 News" (C8N), is available on Spectrum's Jamestown system, featuring a mix of local news content and content from
Spectrum News Buffalo.
</item 3>

<item 4>
KWXL-LP
KWXL-LP (98.7 FM) is a high school radio station broadcasting a variety format.

 Licensed to Tucson, Arizona, United States, the station serves the Tucson area.

 The station is currently owned by the Tucson Unified School District.

 KWXL-LP is Tucson's only high school radio station.

 It is also a news radio station for students who attend Pueblo High Magnet School.

 Students broadcasting over the radio station are enrolled in a "Writing/Reporting for Broadcasting" class with instructor Sarah Walson.

 Originally started by Douglas Potter, who retired in 2006.

 Listeners can also find FM 98.7, KWXL on iTunes.
</item 4>

<item 5>
Spectrum News Rochester and Buffalo are Charter-owned 24-hour regional news channels covering Rochester/Finger Lakes and Buffalo/Western New York; Buffalo also
supplies Jamestown’s mixed-content Cable 8 News feed. Milwaukee’s WDJT-TV is a Weigel-owned CBS station in a four-station group. Chicago’s Fox-owned WFLD is
paired with WPWR-TV. Jacksonville’s Tegna-owned NBC affiliate WTLV and ABC affiliate WJXX share studios and form a duopoly
</item 5>

<item 6>
KLIK
In the 1970s and early 1980s KLIK was known as the Live 95 as its broadcasts were all programmed by live deejays, talk hosts and newscasters rather than by a
satellite or automation system.

 KLIK once operated with an FM sister station in the 1970s and 1980s known was KJFF 106.9 FM a 100,000 watt semi-automated easy listening music station with a
large regional coverage signal.

 In the early 1980s KLIK and KJFF-FM together were sold by the local Jefferson City operators to a regional group broadcaster, and newspaper publisher, Brill
Media.

 In about 1982, KJFF-FM 106.9 FM became an adult contemporary music station, initially with a satellite delivered music format, and easy listening music was
phased out along with the KJFF call letters which were replaced by the new FM call signs of KTXY.

 KLIK 950 AM transitioned over from AC/Contemporary music at about the same time to a 24-hour-a-day live country/western format known as 95 Country.
</item 6>

<item 7>
KLIK
KLIK (1240 AM), branding as Newstalk 1240, is a radio station broadcasting a News Talk Information format.

 Licensed to Jefferson City, Missouri, United States, the station serves the Columbia, Missouri area.

 The station is currently owned by Cumulus Media and features programing from ABC Radio and Westwood One.

 KLIK also operates a local news operation with sister station KFRU (1400 AM in Columbia, Missouri).

 From 1954 until September 8, 1999, KLIK was located at 950 AM, transmitting with a daytime power of 5000 watts and a nighttime power of 500 watts (directional)
from a four tower array about 3.2 miles south of Jefferson City.

 Early owners of KLIK broadcast a varied format of news and talk programs including music programs of middle of the road, top 40, adult contemporary and country
music as 95 KLIK.

 For many years, KLIK and KJFF as the two largest regional radio stations (the most powerful AM and FM station in the region) dominated radio listenership in
cumulative market share in the Columbia-Jeff City Market of Central Missouri.
</item 7>

<item 8>
KXMB-TV
KXMB-TV, channel 12, is the CBS-affiliated television station for Bismarck, North Dakota.

 It broadcasts a high definition digital signal on VHF channel 12 (or virtual channel 12.1 via PSIP) from a transmitter near St. Anthony.

 The station can also be seen on Midcontinent cable channel 11 in Bismarck-Mandan, and cable channel 12 in most other areas.

 There is a high definition feed provided on Midcontinent digital channel 611.
</item 8>

<item 9>
KHSL-TV
KHSL-TV, virtual channel 12 (UHF digital channel 43) is a CBS-affiliated television station located in Chico, California, United States, that also serves
Redding.

 The station is owned by Heartland Media as part of a duopoly with NBC affiliate KNVN (channel 24), which is owned by Maxair Media but operated by Heartland
through a local marketing agreement.

 The two stations share studios at the corner of Eaton Road and Silverbell Road on the northwest side of Chico, while its transmitter is located along Cohasset
Road in rural Butte County northwest of Paradise.
</item 9>

<item 10>
WDJT-TV
WDJT-TV, virtual channel 58 (UHF digital channel 46), is a CBS-affiliated television station licensed to Milwaukee, Wisconsin, United States.

 The station is owned by Chicago-based Weigel Broadcasting, as part of a duopoly with Racine-licensed independent station WMLW-TV (channel 49), and is also a
sister station to MeTV owned-and-operated station WBME-CD (channel 41, which is also carried via WDJT's DT2 subchannel) and Telemundo affiliate WYTU-LD (channel
63).

 All four stations share studio facilities located on South 60th Street in Milwaukee (near West Allis); WDJT's transmitter is located in Milwaukee's Lincoln
Park (next to the transmitter belonging to ABC affiliate WISN-TV, channel 12).
</item 10>

<item 11>
Spectrum News Rochester
Spectrum News Rochester (formerly Time Warner Cable News Rochester) is an American cable news television channel that is owned by Charter Communications through
its acquisition of Time Warner Cable in May 2016, as an affiliate of its Spectrum News slate of regional news channels.

 The channel provides 24-hour rolling news coverage focused primarily on Rochester, New York and the nearby Genesee River and Finger Lakes regions.
</item 11>

<item 12>
KRBT (1340 AM, Eveleth, MN), owned by Range Broadcasting, airs Red Zone sports programming; formerly WEVE, it became talk radio in 1998 and sports/talk after
ownership changes in 2011–12. KWXL-LP (98.7 FM, Tucson), Tucson Unified School District’s high-school variety/news station, serves Pueblo students. KQIP-LP
(107.1 FM, Chico), owned by Calvary Chapel, broadcasts Bible
</item 12>

<item 13>
WJXX
WJXX, virtual channel 25 (VHF digital channel 10), is an ABC-affiliated television station serving Jacksonville, Florida, United States that is licensed to
Orange Park.

 The station is owned by the Tegna Media division of Tegna, Inc., as part of a duopoly with Jacksonville-licensed NBC affiliate WTLV (channel 12) (ironically a
former ABC affiliate itself from 1980 to 1988).

 The two stations share studio facilities on East Adams Street (near EverBank Field) in downtown Jacksonville; WJXX's transmitter is located on Eve Drive in the
city's Kilarney Shores section.
</item 13>

<item 14>
WTLV
WTLV, virtual channel 12 (VHF digital channel 13), is an NBC-affiliated television station licensed to Jacksonville, Florida, United States.

 The station is owned by the Tegna Media division of Tegna, Inc., as part of a duopoly with Orange Park-licensed ABC affiliate WJXX (channel 25).

 The two stations share studio facilities on East Adams Street (near EverBank Field) in downtown Jacksonville; WTLV's transmitter is located on Eve Drive in the
city's Killarney Shores section.
</item 14>

<item 15>
WFLD
WFLD, virtual channel 32 (UHF digital channel 31), is a Fox owned-and-operated television station licensed to Chicago, Illinois, United States.

 The station is owned by the Fox Television Stations division of 21st Century Fox, and operates as part of a television duopoly with Gary, Indiana-licensed
primary CW affiliate and secondary MyNetworkTV owned-and-operated station WPWR-TV (channel 50).

 The two stations share studio and office facilities located at Michigan Plaza on North Michigan Avenue in the Chicago Loop; WFLD's transmitter is based at the
Willis Tower on South Wacker Drive in the Loop business district.

 On cable, the station can be seen on Comcast Xfinity channel 12 in most parts of the Chicago area.
</item 15>

<item 16>
KUSC
KUSC (91.5 MHz FM) is a listener-supported classical music radio station broadcasting from downtown Los Angeles, California, United States.

 KUSC is owned and operated by the University of Southern California, which also operates student-run Internet station KXSC (AM) and San Francisco's classical
station KDFC.

 It is the largest non-profit classical music station in the country and the only classical radio station in the Greater Los Angeles Area.

 In February 2014, public radio station KCRW of Santa Monica announced that it would buy the Santa Barbara Foundation's classical station KDB (FM) 93.7 in Santa
Barbara for $1 million.

 The transaction will allow KCRW to begin using KQSC, USC's current repeater station in Santa Barbara, as a repeater for KCRW's programming, while transferring
KUSC's classical programming from KQSC to KDB, thus perpetuating KDB's role as Santa Barbara's classical station.

 The legacy KDB call letters have been retained.
</item 16>

<item 17>
KWCH-DT
KWCH-DT, virtual channel 12 (UHF digital channel 19), is a CBS-affiliated television station serving Wichita, Kansas, United States that is licensed to
Hutchinson.

 The station is owned by Gray Television, as part of a duopoly with CW affiliate KSCW-DT (channel 33); Gray also operates Univision affiliate KDCU-DT (channel
31) under a joint sales agreement with owner Entravision Communications Corporation.

 KWCH and KSCW share studio facilities and KDCU's master control operations are located on 37th Street in northeast Wichita; KWCH maintains transmitter
facilities located in rural northeastern Reno County (south-southeast of Buhler).
</item 17>

<item 18>
KDCU-DT
KDCU-DT, virtual and UHF digital channel 31, is a Univision-affiliated television station serving Wichita, Kansas, United States that is licensed to Derby.

 The station is owned by the Entravision Communications Corporation; Gray Television, which owns CBS affiliate KWCH-DT (channel 12) and CW affiliate KSCW-DT
(channel 33), operates KDCU under a joint sales agreement.

 KDCU's offices and master control operations are based at KWCH and KSCW's joint studio facilities on 37th Street in northeast Wichita; KDCU maintains
transmitter facilities located in rural northwestern Sedgwick County (northeast of Colwich).

 On cable, the station is available in standard definition on Cox Communications channel 15 and AT&T U-verse channel 31, and in high definition on Cox digital
channel 2015 and U-verse channel 1031.
</item 18>

<item 19>
KMBC-TV
KMBC-TV, virtual channel 9 (UHF digital channel 29), is the ABC-affiliated television station licensed to Kansas City, Missouri, United States and also serving
Kansas City, Kansas.

 The station is owned by the Hearst Television subsidiary of the Hearst Corporation, as part of a duopoly with CW affiliate KCWE (channel 29).

 The two stations share studio facilities located at the Winchester Business Center on Winchester Avenue and East 63rd Street (near Swope Park, off of I-435) in
southeastern Kansas City, Missouri; KMBC-TV maintains transmitter facilities located near the Blue River in eastern Kansas City.

 On cable, KMBC-TV is available on Charter Spectrum, Comcast Xfinity and Consolidated Communications channel 12, and Google Fiber and AT&T U-verse channel 9.

 There is a high definition feed provided on Spectrum digital channel 1200, Xfinity channel 812, Consolidated channel 610 and U-verse channel 1009.
</item 19>

<item 20>
KVKI-FM
KVKI-FM (96.5 FM) is a radio station broadcasting an adult contemporary music format.

 Licensed to Shreveport, Louisiana, United States, the station serves the Shreveport area.

 The station is currently owned by Townsquare Media.

 Its studios are shared with its other five sister stations in West Shreveport (one mile west of Shreveport Regional Airport), and the transmitter is in
Blanchard, Louisiana.

 The call letters were originally KBCL, and later became religious station KEPT, before the call letters were changed to KVKI to be similar to the call letters
of the popular KVIL radio station in Dallas, Texas.
</item 20>
=== END ITEM id=f637165bb7104e2c ===

=== ITEM id=a488eade37c3524b ===
Gold sentences and facts:
Sentence 0: John Alexander (born 5 October 1955) is an English former footballer who holds the post of club secretary at Manchester United.
  Fact 0.0: John Alexander was born on 5 October 1955.
  Fact 0.1: John Alexander is English.
  Fact 0.2: John Alexander is a former footballer.
  Fact 0.3: John Alexander holds the post of club secretary at Manchester United.
Sentence 1:  Born in Liverpool, Alexander began his football career with a club called Ulysses, before being picked up by Millwall, for whom he made his league debut in 1976.
  Fact 1.0: John Alexander was born in Liverpool.
  Fact 1.1: John Alexander began his football career with a club called Ulysses.
  Fact 1.2: John Alexander was later picked up by Millwall.
  Fact 1.3: John Alexander made his league debut for Millwall in 1976.
Sentence 2:  He is the uncle of Liverpool player Trent Alexander-Arnold.
  Fact 2.0: John Alexander is the uncle of Liverpool player Trent Alexander-Arnold.
Sentence 3: Trent John Alexander-Arnold (born 7 October 1998) is an English professional footballer who plays as a right-back for Premier League club Liverpool.
  Fact 3.0: Trent John Alexander-Arnold was born on 7 October 1998.
  Fact 3.1: Trent John Alexander-Arnold is English.
  Fact 3.2: Trent John Alexander-Arnold is a professional footballer.
  Fact 3.3: Trent John Alexander-Arnold plays as a right-back.
  Fact 3.4: Trent John Alexander-Arnold plays for Premier League club Liverpool.

Retrieved items:
<item 1>
Kathryn Drysdale
Kathryn Drysdale (born December 1981) is an English actress known for her role as Grace Shelley in The West End show "The Ruling Class" opposite James Mcavoy,
as Taylor in the movie "St Trinian's", Rhoda Swartz in Mira Nair's Vanity Fair, and Louise Brooks in the BBC comedy series "Two Pints of Lager and a Packet of
Crisps" from 2001 until her departure from the show in 2009.

 She has also starred in the fourth series of the ITV sitcom "Benidorm" and as Brownwell in William Boyd's award-winning "Any Human Heart" opposite Jim
Broadbent.

 She previously worked with Broadbent on Mira Nair's feature adaptation of William Thackery's "Vanity Fair" starring Reese Witherspoon.

 She played the role of mixed-race heiress Rhoda Swartz.

 She is also known for her role as Lizzie in the drama series "Tripping Over" by Mike Bullen.

 She appeared in "Doctor Who" as Bliss in the episode "Love & Monsters".

 She currently plays Meghan Markle in season 2 of "The Windsors".
</item 1>

<item 2>
Billy Morgan (footballer, born 1891)
William Albert L. Morgan (3 November 1891 – after 1927) was an English professional footballer born in Old Hill, Cradley Heath, Staffordshire, who played either
at outside left or inside left.

 He played for Birmingham, Coventry City and Crystal Palace in the Football League, and was capped once for a Football League representative side.
</item 2>

<item 3>
Walter Ward (footballer)
Walter Ward (1869 – after 1890) was an English professional footballer born in Birmingham who played in the Football Alliance for Small Heath.

 During the 1890–91 season, Ward deputised for regular goalkeeper Chris Charsley when Charsley's duties as a serving police officer demanded his absence from
the side.
</item 3>

<item 4>
Nick Powell
Nicholas Edward "Nick" Powell (born 23 March 1994) is an English professional footballer who plays for Wigan Athletic as a midfielder.

 He began his career at Crewe Alexandra, initially as a forward, making his debut at the age of 16.

 After impressing for Crewe Alexandra during the 2011–12 season, including scoring in their 2–0 victory in the League Two play-off Final, he moved to Manchester
United in July 2012.

 Unable to break into the Manchester United first team, however, he went on loan to Wigan Athletic, Leicester City and Hull City before being released in June
2016.

 He joined Wigan Athletic in July 2016.

 He has represented England at under-16, under-17, under-18, under-19 and under-21 levels.
</item 4>

<item 5>
Heather Watson
Heather Miriam Watson (born 19 May 1992) is a British tennis player and a Wimbledon Mixed Doubles Champion.

 She is a former British No.1 and current British No. 2 behind Johanna Konta.
</item 5>

<item 6>
William McCourty
William McCourty (1884 – 10 December 1917) was an English professional footballer born in Morpeth, Northumberland, who played in the Football League for
Birmingham.

 McCourty, a former coal miner who played at left half, joined Birmingham in May 1909.

 He made his debut in the Second Division on 13 September 1909, deputising for the injured Tommy Daykin in a home game against Glossop which finished as a 2–2
draw, and was never picked again, returning to non-league football the following year.
</item 6>

<item 7>
Liverpool F.C. league record by opponent
Liverpool Football Club is an English association football club based in Liverpool, Merseyside, which competes in the top tier of English football, for the
2015–16 season.

 The club was formed in 1892 following a disagreement between the board of Everton and club president John Houlding, who owned the club's ground, Anfield.

 The dispute over rent resulted in Everton leaving Anfield for Goodison Park, which left Houlding with an empty stadium.

 Not content for his ground to lay idle, he created his own club: Liverpool.

 Liverpool joined the Lancashire League on their foundation before the 1892–93 season.

 They ended their inaugural season as league champions, and were elected to The Football League soon afterwards.

 The club remained in The Football League until 1992, when its First Division was superseded as English football's top level by the newly formed Premier League.
</item 7>

<item 8>
Clare Taylor
Clare Elizabeth Taylor MBE (born 22 May 1965) is an English sportswoman, the first woman to have played on a World Cup team in both cricket and football.

 She represented England at both cricket, as a member of the winning World Cup cricket team in 1993, and football (World Cup 1995).

 She was awarded the MBE in the Queen's Birthday Honours in 2000 for her services to women’s sport.

 Taylor attended Moor End High School and still has her name on the athletics records board.
</item 8>

<item 9>
Ejikeme Ikwunze
Ejikeme Ikwunze, popularly called Mr Football, is an international figure in Nigeria's sporting community.

 He is a sports columnist and contributes articles to several international sports magazines as well as Nigerian Newspapers including the "National Ambassador",
"Vanguard", "ThisDay" and the "Daily Champion".

 He also features as a sports commentator on several stations such as "Federal Radio Corporation of Nigeria", the "BCA Radio", "Abia Television" and "Pacesetter
Radio".
</item 9>

<item 10>
John Alexander (footballer, born 1955)
John Alexander (born 5 October 1955) is an English former footballer who holds the post of club secretary at Manchester United.

 Born in Liverpool, Alexander began his football career with a club called Ulysses, before being picked up by Millwall, for whom he made his league debut in
1976.

 After scoring twice in 15 appearances over the course of two years with Millwall, he moved to Reading; he enjoyed greater success with Reading, scoring nine
goals in 25 games.

 In 1981, he joined Northampton Town, but spent just one season with them before retiring from football at the age of 26 in 1982.

 Upon retiring from football, Alexander got a job with the BBC, but he later returned to football as club secretary at Watford.

 In 2000, he took up the same post at Tottenham Hotspur, spending 10 years there before applying for the same job at Manchester United, where he would replace
the retiring Ken Ramsden.

 He took over at Manchester United on 1 July 2010.

 He is the uncle of Liverpool player Trent Alexander-Arnold.
</item 10>

<item 11>
Tommy Bell (footballer, born 1906)
Thomas Bell (9 November 1906 – 1983) was an English professional footballer born in Seaham Harbour.

 He could play at inside right, centre forward and right half and was a regular goalscorer throughout his professional career.
</item 11>

<item 12>
John Logan (footballer, born 1912)
John William Logan (16 August 1912 – October 1980) was an English professional footballer born in Horden, near Peterlee, County Durham who played in the
Football League for Darlington, Barnsley and Sheffield Wednesday.

 He played as a wing half.
</item 12>

<item 13>
Charlie Leatherbarrow
Charles Leatherbarrow (born Letherbarrow) (16 January 1870 – 26 December 1940) was an English professional footballer born in Banbury who played in the Football
League for Rotherham Town, Walsall Town Swifts and Small Heath.

 He played at inside right or centre forward.
</item 13>

<item 14>
Trent Alexander-Arnold
Trent John Alexander-Arnold (born 7 October 1998) is an English professional footballer who plays as a right-back for Premier League club Liverpool.

 He is an academy graduate of Liverpool and made his senior debut for the club in 2016, aged 18.

 The following year, he won the club's Young Player of the Season award.

 He has also represented England at all youth levels from under-16 through to under-19.

 Due to the length of his name, his surname is shortened to Alexander for Premier League fixtures.
</item 14>

<item 15>
Arthur Millard
Arthur Arnold Millard (1869 – after 1891) was an English professional footballer born in Birmingham who played in the Football Alliance for Small Heath.

 Millard had a good goalscoring record before joining Small Heath.

 In his three games in the Football Alliance and one in the FA Cup Millard scored three goals, but he returned to local football at the end of the 1891–92
season.
</item 15>

<item 16>
Jack Charlton
John Charlton, OBE, DL (born 8 May 1935) is an English former footballer and manager who played as a defender.

 He was part of the England team that won the 1966 World Cup.

 He is the elder brother of former Manchester United forward Bobby Charlton, who was also a teammate in England's World Cup final victory.

 He spent his entire club career with Leeds United from 1950 to 1973, helping the club to the Second Division title (1963–64), First Division title (1968–69),
FA Cup (1972), League Cup (1968), Charity Shield (1969), Inter-Cities Fairs Cup (1968 and 1971), as well as one other promotion from the Second Division
(1955–56) and five second-place finishes in the First Division, two FA Cup final defeats and one Inter-Cities Fairs Cup final defeat.

 His 629 league and 762 total competitive appearances are club records.

 In 2006, Leeds United supporters voted Charlton into the club's greatest ever XI.
</item 16>

<item 17>
Football Weekly
Football Weekly is a podcast about football, hosted by "The Guardian" newspaper in the United Kingdom.

 Originally provided weekly (as its name suggests), its popularity led to a mid-weekly spinoff, "Football Weekly Extra".

 "Football Weekly" airs on Mondays during the European football season, after the weekend's fixtures, while "Football Weekly Extra" airs on Thursdays.

 During the Euro 2008, World Cup 2010, Euro 2012, World Cup 2014 and Euro 2016 tournaments the podcast aired daily.
</item 17>

<item 18>
Darko Kovačević
Darko Kovačević (] ; Serbian Cyrillic: ; born 18 November 1973) is a Serbian former footballer who played as a forward.

 He began his career in Serbia with Proleter Zrenjanin and subsequently played for Red Star Belgrade, with whom he won a Yugoslav League title and two Yugoslav
Cups.

 His prolific performances earned him a move to Premier League side Sheffield Wednesday, although his time in England was less successful.

 He is mainly known for his spells at Real Sociedad where his offensive partnership with Nihat Kahveci was one of the best in Spain.

 Kovačević also had positive spells with Italian club Juventus and Greek side Olympiacos.

 At international level, he represented Yugoslavia at the 1998 FIFA World Cup and at UEFA Euro 2000.
</item 18>

<item 19>
Adnan Januzaj
Adnan Januzaj (] ; born 5 February 1995) is a Belgian professional footballer who plays as a winger for Spanish club Real Sociedad.

 Born and raised in Brussels, he began his career with Anderlecht before joining Manchester United in 2011 at the age of 16.

 Januzaj broke into the Manchester United first-team under manager David Moyes during the 2013–14 season, but struggled for opportunities under Moyes'
successors Louis van Gaal and José Mourinho, and had loan spells at Borussia Dortmund and Sunderland before joining Real Sociedad in July 2017.

 Januzaj made his full international debut in 2014 and later that year played for Belgium at the World Cup.
</item 19>

<item 20>
Wilton Lines
Wilton Lines (fl.

 1889–1890) was an English professional footballer born in Birmingham.

 Lines played seven games for Small Heath in the inaugural 1889–90 season of the Football Alliance, covering a variety of forward positions, but was unable to
displace the established forwards.
</item 20>
=== END ITEM id=a488eade37c3524b ===
