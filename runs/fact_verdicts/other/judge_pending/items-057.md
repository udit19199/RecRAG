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

=== ITEM id=611e11c4e4b25311 ===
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
Capital punishment in Australia
Australian Federal Police . Retrieved 3 December 2017 . Jump up ^ Finlay , Lorraine ( March 2011 ) . `` Exporting the Death Penalty ? Reconciling International
Police Cooperation and the Abolition of the Death Penalty in Australia '' ( pdf ) . Sydney Law Review . 33 ( 1 ) : 95 -- 117 . ISSN 0082 - 0512 . Retrieved 3
December 2017 . Jump up ^ Traditional Aboriginal Law and Punishment Archived 6 March 2009 at the Wayback Machine . -- Part V -- Aboriginal Customary Law and the
Criminal Justice System , Law Reform Commission of Western Australia -- Aboriginal Customary Laws Discussion Paper Jump up ^ `` British Justice '' . Museum
Victoria Australia . Retrieved 14 March 2017 . Jump up ^ The Hanging of Ronald Ryan : 40 Years Later Archived 28 December 2007 at the Wayback Machine ...
Cosmos.bcst.yahoo.com ( 2009 - 08 - 27 ) . Retrieved on 2012 - 09 - 10 . Jump up ^ Biography -- Jean Lee -- Australian Dictionary of Biography .
</item 1>

<item 2>
Connecticut Compromise
Eighteenth Amendment Unsuccessful Equal Rights District of Columbia Voting Rights List of Amendments Bill of Rights ( Amendments 1 -- 10 ) Reconstruction
Amendments ( Amendments 13 -- 15 ) Amendment proposals in Congress Convention to propose amendments State ratifying conventions Formation History Articles of
Confederation Mount Vernon Conference Annapolis Convention Philadelphia Convention Virginia Plan New Jersey Plan Connecticut Compromise Three - Fifths
Compromise Committee of Detail Signing Independence Hall Syng inkstand The Federalist Papers Anti-Federalist Papers Massachusetts Compromise Virginia Ratifying
Convention Hillsborough Convention Rhode Island ratification Drafting and ratification timeline Clauses Appointments Appropriations Assistance of Counsel Bills
of credit Case or Controversy Citizenship Commerce Compact Compulsory Process Confrontation Congressional enforcement Contract Copyright and Patent Double
Jeopardy Due Process Equal Protection Establishment Exceptions Excessive Bail Ex post facto Extradition Free Exercise Free Speech Fugitive Slave Full Faith and
Credit General Welfare Guarantee Impeachment Import - Export Ineligibility Militia Natural - born citizen Necessary and Proper New States No Religious Test Oath
or Affirmation Origination Petition Postal Presentment Privileges and Immunities Privileges or Immunities Recess appointment Recommendation Self - Incrimination
Speech or Debate Speedy Trial State of the Union Supremacy
</item 2>

<item 3>
Graph query row:
entity: Comprehensive Crime Control Act of 1984
relationship: PART_OF
related: Sentencing Reform Act
role: None
context: None
relationship_detail: None
relation: None
fact: None
</item 3>

<item 4>
Sentencing Reform Act
eNotes . Retrieved 9 August 2011 . Jump up ^ `` FREQUENTLY ASKED QUESTIONS ABOUT THE LACK OF PAROLE FOR FEDERAL PRISONERS '' ( Archive ) . Families Against
Mandatory Minimums . p. 2 / 4 . Retrieved on December 13 , 2015 . Jump up ^ Stith , Kate ; Koh , Steve Y. ( 1993 ) . `` The Politics of Sentencing Reform : The
Legislative History of the Federal Sentencing Guidelines '' . Faculty Scholarship Series . Yale Law School . Retrieved 9 August 2011 . This United States
federal legislation article is a stub . You can help Wikipedia by expanding it .
</item 4>

<item 5>
Graph query row:
entity: United States Sentencing Commission
relationship: RELATED_TO
related: Sentencing Reform Act
role: None
context: None
relationship_detail: None
relation: None
fact: None
</item 5>

<item 6>
National Flood Insurance Program
The CBRA enacted a set of maps depicting the John H. Chafee Coastal Barrier Resources System ( CBRS ) in which federal flood insurance is unavailable for new or
significantly improved structures . The National Flood Insurance Reform Act of 1994 codified the Community Rating System ( an incentive program that encourages
communities to exceed the minimal federal requirements for development within floodplains ) within the NFIP . The program was further amended by the Flood
Insurance Reform Act of 2004 , with the goal of reducing `` losses to properties for which repetitive flood insurance claim payments have been made . '' The
Biggert -- Waters Flood Insurance Reform Act of 2012 ( Biggert - Waters ) modified the NFIP . At the conclusion of 2011 , as Congress passed Biggert - Waters ,
the NFIP cumulative debt was over $17 billion . A core principle of Biggert - Waters was to change the NFIP premiums to match actuarial risk - based premiums
that better reflected the expected losses and real risk of flooding . These changes included removing discounts to many policies which were being sold below
actual actuarial risk targets and eliminating `` grandfathering '' of older rates .
</item 6>

<item 7>
Whistleblower Protection Act
Specifically , the Federal Circuit has wrongly accorded a narrow definition to the type of disclosure that qualifies for whistleblower protection . Additionally
, the lack of remedies under current law for most whistleblowers in the intelligence community and for whistleblowers who face retaliation in the form of
withdrawal of the employee 's security clearance leaves unprotected those who are in a position to disclose wrongdoing that directly affects our national
security . '' S. 743 would address these problems by restoring the original congressional intent of the WPA to adequately protect whistleblowers , by
strengthening the WPA , and by creating new whistleblower protections for intelligence employees and new protections for employees whose security clearance is
withdrawn in retaliation for having made legitimate whistleblower disclosures . S. 743 ultimately became Pub. L. 112 - 199 ( S. Rep. 112 - 155 ) . Related
legislation ( edit ) This section needs to be updated . Please update this article to reflect recent events or newly available information . ( January 2017 ) On
July 14 , 2014 , the United States House of Representatives voted to pass the All Circuit Review Extension Act ( H.R.
</item 7>

<item 8>
California Highway Patrol
Following conviction , Gwaltney was subsequently sentenced to 90 years , being eligible for parole after serving at least 30 years . Gwaltney died in federal
custody from a heart attack . Craig Peyer ( edit ) A former officer from Poway , is serving a 25 - years - to - life prison sentence for the on - duty
strangulation and murder of 20 - year - old Cara Knott on December 27 , 1986 . After she was killed , Knott 's body was discarded over an abandoned highway
bridge . Peyer was convicted of first - degree murder in 1988 . Though he has maintained innocence ever since , Peyer has been denied parole consistently . In
2004 the parole board offered Peyer the chance to prove his alleged innocence by providing a DNA sample to compare against a drop of blood found on Cara 's shoe
, using modern DNA profiling . Peyer declined to provide a sample , nor explain why he declined to do so .
</item 8>

<item 9>
Sentencing Reform Act
Sentencing Reform Act - Wikipedia Sentencing Reform Act Jump to : navigation , search The Sentencing Reform Act , part of the Comprehensive Crime Control Act of
1984 , was a U.S. federal statute intended to increase consistency in United States federal sentencing . It established the United States Sentencing Commission
. It also abolished federal parole , except for persons convicted under federal law before November 1 , 1987 , persons convicted under District of Columbia law
, `` transfer treaty '' inmates , persons who violated military law who are in federal civilian prisons , and persons who are defendants in state cases and who
are under the U.S. Marshals Service Witness Protection Program . The act was passed by large majorities in both houses of Congress . References ( edit ) Jump up
^ `` An Overview of the United States Sentencing Commission '' ( PDF ) . United States Sentencing Commission . United States Sentencing Commission . Retrieved 9
August 2011 . Jump up ^ Barry L. Johnson . `` Sentencing Reform Act ( 1984 ) '' . eNotes . Retrieved 9 August 2011 .
</item 9>

<item 10>
Gerald Ford
Moore fired a single round but missed because the sights were off . Just before she fired a second round , retired Marine Oliver Sipple grabbed at the gun and
deflected her shot ; the bullet struck a wall about six inches above and to the right of Ford 's head , then ricocheted and hit a taxi driver , who was slightly
wounded . Moore was later sentenced to life in prison . She was paroled on December 31 , 2007 , after serving 32 years . Judicial appointments ( edit ) Further
information : Gerald Ford judicial appointment controversies Supreme Court ( edit ) Main article : Gerald Ford Supreme Court candidates John Paul Stevens was
Ford 's only Supreme Court appointment . In 1975 , Ford appointed John Paul Stevens as Associate Justice of the Supreme Court of the United States to replace
retiring Justice William O. Douglas . Stevens had been a judge of the United States Court of Appeals for the Seventh Circuit , appointed by President Nixon .
During his tenure as House Republican leader , Ford had led efforts to have Douglas impeached . After being confirmed , Stevens eventually disappointed some
conservatives by siding with the Court 's liberal wing regarding the outcome of many key issues .
</item 10>

<item 11>
California Highway Patrol
Of the incident , Ronald Reagan , who was governor of California at the time , said the following words : `` If anything worthwhile comes of this tragedy , it
should be the realization by every citizen that often the only thing that stands between them and losing everything they hold dear ... is the man wearing a
badge . '' An emotionally charged follow - up investigation followed the incident , but eventually led to a complete revision of procedures during high - risk
and felony stops . Firearms procedures have also changed fundamentally due to this incident , and physical methods of arrest have been improved . The police
baton and pepper spray have been added to the officer 's arsenal , with more in ‐ depth training in their use . The 25th anniversary of the Newhall Incident was
observed on April 6 , 1995 , at the present Newhall Area office , where a brick memorial pays tribute to Officers James Pence ( 6885 ) , Roger Gore ( 6547 ) ,
Walt Frago ( 6520 ) and George Alleyn ( 6290 ) .
</item 11>

<item 12>
United States Bill of Rights
The most frequently litigated clause of the amendment is the last , which forbids cruel and unusual punishment . This clause was only occasionally applied by
the Supreme Court prior to the 1970s , generally in cases dealing with means of execution . In Furman v. Georgia ( 1972 ) , some members of the Court found
capital punishment itself in violation of the amendment , arguing that the clause could reflect `` evolving standards of decency '' as public opinion changed ;
others found certain practices in capital trials to be unacceptably arbitrary , resulting in a majority decision that effectively halted executions in the
United States for several years . Executions resumed following Gregg v. Georgia ( 1976 ) , which found capital punishment to be constitutional if the jury was
directed by concrete sentencing guidelines . The Court has also found that some poor prison conditions constitute cruel and unusual punishment , as in Estelle
v. Gamble ( 1976 ) and Brown v. Plata ( 2011 ) . Ninth Amendment Main article : Ninth Amendment to the United States Constitution The enumeration in the
Constitution , of certain rights , shall not be construed to deny or disparage others retained by the people .
</item 12>

<item 13>
United States Bill of Rights
194 . ^ Jump up to : Krantz , Sheldon ( 1986 ) . `` Cruel and Unusual Punishment '' . Encyclopedia of the American Constitution . -- via HighBeam Research (
subscription required ) . Retrieved July 16 , 2013 . Jump up ^ `` U * X * L Encyclopedia of U.S. History '' . UXL Encyclopedia of American History . January 1 ,
2009 . Retrieved July 15 , 2013 . ^ Jump up to : Weisberg , Robert ( 1986 ) . `` Capital Punishment '' . Encyclopedia of the American Constitution . -- via
HighBeam Research ( subscription required ) . Retrieved July 16 , 2013 . Jump up ^ `` The Constitution of the United States of America : Analysis and
Interpretation , Centennial Edition , Interim Edition : Alalysis of Cases Decided by the Supreme Court of the United States to June 26 , 2013 '' ( PDF ) .
Washington , DC : U.S. Government Printing Office . 2013 . pp. 1738 -- 39 .
</item 13>

<item 14>
Capital punishment in Australia
During the 19th century , these crimes saw about 80 people hanged each year throughout Australia . Before and after federation , each state made its own
criminal laws and punishments . For a full list see : Main article : List of people legally executed in Australia Commonwealth ( edit ) In 1973 the Death
Penalty Abolition Act 1973 of the Commonwealth abolished the death penalty for federal offences . It provided in Section 3 that the Act applied to any offence
against a law of the Commonwealth , the Territories or under an Imperial Act , and in s . 4 that `` ( a ) person is not liable to the punishment of death for
any offence '' . No executions were carried out under the bridge of the federal government and the passage of the Death Penalty Abolition Act 1973 saw the death
penalty replaced with life imprisonment as their maximum punishment . Since the Commonwealth effects of utilising this Act no more individuals have been exposed
to the death penalty and it is now replaced with life imprisonment . On 11 March 2010 Federal Parliament passed laws that prevent the death penalty from being
reintroduced by any state or territory in Australia .
</item 14>

<item 15>
Mapp v. Ohio
employees , and patients New Jersey v. T.L.O. ( 1985 ) O'Connor v. Ortega ( 1987 ) Skinner v. Railway Labor Executives Ass'n ( 1989 ) National Treasury
Employees Union v. Von Raab ( 1989 ) Vernonia School District 47J v. Acton ( 1995 ) Chandler v. Miller ( 1997 ) Ferguson v. City of Charleston ( 2001 ) Board of
Education v. Earls ( 2002 ) Safford Unified School District v. Redding ( 2009 ) City of Ontario v. Quon ( 2010 ) `` Special needs '' searches : Property of
probationers and parolees Griffin v. Wisconsin ( 1987 ) United States v. Knights ( 2001 ) Samson v. California ( 2006 ) Administrative inspections Frank v.
Maryland ( 1959 ) Camara v. Municipal Court ( 1967 ) See v. City of Seattle ( 1967 ) Marshall v. Barlow 's , Inc. ( 1978 ) Donovan v. Dewey ( 1980 ) New York v.
Burger ( 1983 ) Michigan v.
</item 15>

<item 16>
Whistleblower Protection Act
Legislative history Introduced in the Senate as S. 20 by Carl Levin ( D -- MI ) on January 25 , 1989 Passed the Senate on March 16 , 1989 ( 97 - 0 , Roll call
vote 24 , via Senate.gov ) Passed the House on March 21 , 1989 ( Agreed voice vote ) Signed into law by President George H.W. Bush on April 10 , 1989 The
Whistleblower Protection Act of 1989 , Pub. L. 101 - 12 as amended , is a United States federal law that protects federal whistleblowers who work for the
government and report agency misconduct . A federal agency violates the Whistleblower Protection Act if agency authorities take ( or threaten to take )
retaliatory personnel action against any employee or applicant because of disclosure of information by that employee or applicant . Whistleblowers may file
complaints that they believe reasonably evidences a violation of a law , rule or regulation ; gross mismanagement ; gross waste of funds ; an abuse of authority
; or a substantial and specific danger to public health or safety .
</item 16>

<item 17>
Sentencing Reform Act
This United States federal legislation article is a stub . You can help Wikipedia by expanding it . Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Sentencing_Reform_Act&oldid=813388767 '' Categories : United States federal criminal legislation Penal system in the
United States United States sentencing law 1984 in law 1984 in the United States United States federal legislation stubs Hidden categories : Use dmy dates from
August 2011 All stub articles Talk About Wikipedia Add links This page was last edited on 3 December 2017 , at 12 : 21 . About Wikipedia
</item 17>

<item 18>
Capital punishment in Australia
The last sentence of death in Western Australia ( indeed anywhere in Australia ) was passed in 1984 , but the female killer ( Brenda Hodge ) in question had her
sentence commuted to imprisonment for life , as was customary by this stage . Capital punishment was formally removed from the statutes of the state with the
passage of the Acts Amendment ( Abolition of Capital Punishment ) Act 1984 . South Australia ( edit ) The Adelaide Gaol was the site of forty - four hangings ,
from Joseph Stagg on 18 November 1840 to Glen Sabre Valance , murderer and rapist , on 24 November 1964 and three executions also occurred at Mount Gambier Gaol
. Two Ngarrindjeri men were controversially executed by hanging along the Coorong on 22 August 1840 , after a drumhead court - martial conducted by Police
Commissioner O'Halloran on the orders of Governor George Gawler . The men were found to be guilty of murdering the twenty - five survivors of the shipwreck
Maria a few months before .
</item 18>

<item 19>
Graph query row:
entity: Federal parole
relationship: RELATED_TO
related: Sentencing Reform Act
role: None
context: None
relationship_detail: None
relation: None
fact: None
</item 19>

<item 20>
Capital punishment in Australia
In 2009 a public opinion survey was conducted by Roy Morgan Research where responders were given the question : `` In your opinion , should the penalty for
murder be death or imprisonment ? '' The surveyors conducted the poll for people from 14 and onwards in age with around 687 people completing the survey for
publication . The results of the poll are as follows : Date Death penalty % Imprisonment % Undecided % December 1947 67 24 9 February 1953 68 24 8 April 1962 53
37 10 November 1975 40 43 17 October 1980 43 40 17 January 1986 43 41 16 July 1986 44 40 16 July 1987 49 37 14 February 1989 52 34 14 February 1990 53 35 12
June 1990 51 35 14 May 1992 46 39 15 May .
</item 20>
=== END ITEM id=611e11c4e4b25311 ===

=== ITEM id=f73338f492a019ee ===
Gold sentences and facts:
Sentence 0: Loyalists were American colonists who remained loyal to the British Crown during the American Revolutionary War . At the time they were often called Tories , Royalists , or King 's Men . They were opposed by the Patriots , those who supported the revolution and called them `` persons inimical to the liberties of America '' . Prominent Loyalists repeatedly assured the British government that many thousands of loyalists would spring to arms and fight for the crown . The British government acted in expectation of that , especially in the southern campaigns in 1780 - 81 . In practice , the number of loyalists in military service was far lower than expected . Across the colonies , Patriots watched suspected Loyalists very closely , and would not tolerate any organized Loyalist opposition . Many outspoken or militarily active loyalists were forced to flee , especially to their stronghold of New York City . William Franklin , the royal governor of New Jersey and son of Patriot leader Benjamin Franklin , became the leader of the Loyalists after his release from a Patriot prison in 1778 . He worked to build Loyalist military units to fight in the war , but the number of volunteers was much fewer than London expected .
  Fact 0.0: Loyalists were American colonists who remained loyal to the British Crown during the American Revolutionary War.
  Fact 0.1: Loyalists were called Tories, Royalists, or King's Men at the time.
  Fact 0.2: Loyalists were opposed by the Patriots.
  Fact 0.3: The Patriots were those who supported the revolution.
  Fact 0.4: The Patriots called the Loyalists "persons inimical to the liberties of America."
  Fact 0.5: Prominent Loyalists repeatedly assured the British government that many thousands of loyalists would spring to arms and fight for the Crown.
  Fact 0.6: The British government acted in expectation of that, especially in the southern campaigns in 1780-81.
  Fact 0.7: In practice, the number of loyalists in military service was far lower than expected.
  Fact 0.8: Patriots watched suspected Loyalists very closely across the colonies.
  Fact 0.9: Patriots would not tolerate any organized Loyalist opposition.
  Fact 0.10: Many outspoken or militarily active loyalists were forced to flee.
  Fact 0.11: Loyalists fled especially to their stronghold of New York City.
  Fact 0.12: William Franklin was the royal governor of New Jersey.
  Fact 0.13: William Franklin was the son of Patriot leader Benjamin Franklin.
  Fact 0.14: William Franklin became the leader of the Loyalists after his release from a Patriot prison in 1778.
  Fact 0.15: William Franklin worked to build Loyalist military units to fight in the war.
  Fact 0.16: The number of volunteers for William Franklin's Loyalist military units was much fewer than London expected.

Retrieved items:
<item 1>
Loyalist (American Revolution)
They felt themselves to be weak or threatened within American society and in need of an outside defender such as the British Crown and Parliament . They had
been promised freedom from slavery by the British . They felt that being a part of the British Empire was crucial in terms of commerce and their business
operations . Loyalism and military operations ( edit ) See also : Loyalists fighting in the American Revolution In the opening months of the Revolutionary War ,
the Patriots laid siege to Boston , where most of the British forces were stationed . Elsewhere there were few British troops and the Patriots seized control of
all levels of government , as well as supplies of arms and gunpowder . These actions were not without resistance . Especially in New York , New Jersey , and
parts of North and South Carolina , there was considerable ambivalence about the Patriot cause . Vocal Loyalists , often with the encouragement and assistance
of royal governors , recruited people to their side . In the South Carolina backcountry Loyalist recruitment oustripped that of Patriots .
</item 1>

<item 2>
Loyalist (American Revolution)
Many active Church of England members became Loyalists . Some recent arrivals from Britain , especially those from Scotland , had a high Loyalist proportion .
Loyalists in the southern colonies were suppressed by the local Patriots , who controlled local and state government . Many people -- including former
Regulators in North Carolina -- refused to join the rebellion , as they had earlier protested against corruption by local authorities who later became
Revolutionary leaders . The oppression by the local Whigs during the Regulation led to many of the residents of backcountry North Carolina sitting out the
Revolution or siding with the Loyalists . In areas under Patriot control , Loyalists were subject to confiscation of property , and outspoken supporters of the
king were threatened with public humiliation such as tarring and feathering , or physical attack . It is not known how many Loyalist civilians were harassed by
the Patriots , but the treatment was a warning to other Loyalists not to take up arms . In September 1775 , William Drayton and Loyalist leader Colonel Thomas
Fletchall signed a treaty of neutrality in the interior community of Ninety Six , South Carolina .
</item 2>

<item 3>
Loyalist (American Revolution)
Approximately half the colonists of European ancestry tried to avoid involvement in the struggle -- some of them deliberate pacifists , others recent immigrants
, and many more simple apolitical folk . The patriots received active support from perhaps 40 to 45 percent of the white populace , and at most no more than a
bare majority . A jury finding from Kentucky County , Virginia in July 1780 , confiscating lands of two men adjudged to be British subject . Daniel Boone was
listed as a member of the jury . Before Calhoon 's work , estimates of the Loyalist share of the population were somewhat higher , at about one - third , but
these estimates are now rejected as too high by most scholars . In 1968 historian Paul H. Smith estimated there were about 400,000 Loyalists , or 16 % of the
white population of 2.25 million in 1780 .
</item 3>

<item 4>
Loyalist (American Revolution)
Benjamin Franklin to Baron Francis Maseres , June 26 , 1785 ( Opinion of Benjamin Franklin on persons who called themselves `` Loyalists '' , whom he judged
better called `` Royalists '' ) Bibliography of the Loyalist Participation in the American Revolution compiled by the United States Army Center of Military
History `` Black Loyalists : Our History , Our People '' Haldimand Collection The main source for historians in the study of the settlement of the American
Loyalists in Canada . More than 20,000 letters and documents , now fully indexed , and free on the Web . James Chalmers and `` Plain Truth '' ( A Loyalist
Answers Thomas Paine ) The Loyalist Declaration of Independence published in The Royal Gazette , ( New York ) on November 17 , 1781 ( Transcription provided by
Bruce Wallace and posted on The On - Line Institute for Advanced Loyalist Studies . )
</item 4>

<item 5>
Loyalist (American Revolution)
David Farnsworth ( d . 1778 ) , British agent hanged for his participation in a plot to undermine the American economy by distributing counterfeit currency
Elizabeth Graeme Fergusson , female Loyalist who wrote poems lamenting her husband 's desertion of her . These poems shared the grief that she and other women
left behind were feeling . William Franklin ( ca . 1730 -- 1813 ) , Governor of New Jersey , son of Benjamin Franklin Rebecca Franks ( 1760 -- 1823 ) ,
prominent member of Loyalist society in Philadelphia , Pennsylvania during the American Revolution Shaddrick Furman , a Virginia free black , was a guide and
information source for British troops . Upon his capture by Patriots , he was beaten and blinded . He received a pension of £ 18 per year for life from the
Loyalist Claims Commission .
</item 5>

<item 6>
Loyalist (American Revolution)
Historian Robert Middlekauff summarized scholarly research on the nature of Loyalist support as follows : The largest number of loyalists were found in the
middle colonies : many tenant farmers of New York supported the king , for example , as did many of the Dutch in the colony and in New Jersey . The Germans in
Pennsylvania tried to stay out of the Revolution , just as many Quakers did , and when that failed , clung to the familiar connection rather than embrace the
new . Highland Scots in the Carolinas , a fair number of Anglican clergy and their parishioners in Connecticut and New York , a few Presbyterians in the
southern colonies , and a large number of the Iroquois Indians stayed loyal to the king . Johnson Hall , seat of Sir John Johnson in the Mohawk Valley New York
City and Long Island were the British military and political base of operations in North America from 1776 to 1783 and had a large concentration of Loyalists ,
many of whom were refugees from other states . According to Calhoon , Loyalists tended to be older and wealthier , but there were also many Loyalists of humble
means .
</item 6>

<item 7>
Loyalist (American Revolution)
Martin v. Hunter 's Lessee Maryland Loyalists Battalion Tory Treaty of Paris ( 1783 ) United Empire Loyalist References ( edit ) Jump up ^ Barbara Smith ( 2013
) . The Freedoms We Lost : Consent and Resistance in Revolutionary America . New Press . p. 142 . Jump up ^ Jack P. Greene and J.R. Pole , eds , A Companion to
the American Revolution ( 2004 ) pp. 246 , 399 , 641 -- 2 Jump up ^ Calhoon , `` Loyalism and neutrality '' , p. 235 ; Middlekauff ( 2005 ) pp. 563 -- 564 ;
Thomas B. Allen , Tories : Fighting for the King in America 's First Civil War ( 2010 ) p. xx Jump up ^ Andrews , p. 284 Jump up ^ Jassanoff , ch 1 Jump up ^
Robinson , Charles Walker . Life of Sir John Beverly Robinson , bart. , C.B. , D.C.L. , chief - justice of Upper Canada . 1904 , page 469 .
</item 7>

<item 8>
Loyalist (American Revolution)
`` Rip Van Winkle '' ( 1819 ) , short story by Washington Irving The Spy : a Tale of the Neutral Ground ( 1821 ) , novel by James Fenimore Cooper Oliver Wiswell
( 1940 ) , a novel by Kenneth Roberts The Book of Negroes ( 2007 ) by Lawrence Hill The Fort ( 2010 ) , novel by Bernard Cornwell Notable Loyalists ( edit )
Samuel Adams ( 1730 -- 1810 ) , Vermont physician ; not related to Samuel Adams the Patriot leader in Boston Rev. H. Addison of Maryland was forbidden to ever
live in his home state after the Revolution . Rev. John Agnew ( d . 1812 , New Brunswick ) served a Church of England parish in Suffolk , Virginia . Samuel
Aikens , Land grant dated 2 June 1785 Guysborough , Nova Scotia , Canada Andrew Allen ( 1740 -- 1825 ) , Pennsylvanian Delegate to the Second Continental
Congress Isaac Allen ( d .
</item 8>

<item 9>
Loyalist (American Revolution)
8 , No. 1 ( October 2007 ) . Why Were Some of Our Ancestors Tories ? Videos ( edit ) a lecture by Maya Jasanoff . `` An Imperial Disaster ? The Loyalist
Diaspora after the American Revolution '' . youtube . Thomas B. Allen . `` Video discussing his book '' . Tories : Fighting for the King in America 's First
Civil War . Thomas B. Allen . `` Lecture on his book at the Library of Congress '' . Tories : Fighting for the King in America 's First Civil War . YaleCourses
YouTube ( March 18 , 2011 ) . `` Who Were the Loyalists ? ( Youtube video ) '' . The American Revolution ( HIST 116 ) , Session 9 ( of 25 ) . Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Loyalist_(American_Revolution)&oldid=838344662 '' Categories : Loyalists in the American Revolution African Americans
in the American Revolution American diaspora American exiles American people of the American Revolution American refugees American Revolution American
Revolutionary War Black
</item 9>

<item 10>
Loyalist (American Revolution)
1778 ) , led a band of Tories , commissioned by Lord Dunmore , who upon capture was executed John Randolph ( 1727 -- 1784 ) , King 's Attorney for Virginia Anna
Rawle , a women loyalist who used letter - diaries to spy and transfer information about Rebels in PA to loyalist in New York James Rivington 1734 - 1802
Loyalist editor of Rivington Gazette and a Patriot Spy Colonel Beverley Robinson ( 1723 -- 1792 ) , of New York , Loyal American Regiment Lieutenant - Colonel
Robert Rogers ( 1731 -- 1795 ) , commander of Rogers ' Rangers / Queen 's Rangers to 1777 ( now The Queen 's York Rangers ( 1st American Regiment ) ( RCAC ) ) ,
innovator of ranging tactics Peggy Shippen ( 1760 -- 1804 ) , Philadelphia socialite and second wife of Benedict Arnold John Graves Simcoe ( 1752 -- 1806 ) ,
commander of Queen 's Rangers from 1777 ( now The Queen 's York Rangers ( 1st American Regiment ) ( RCAC ) ,
</item 10>

<item 11>
Loyalist (American Revolution)
George Washington 's Mount Vernon . Jump up ^ `` The Loyalists '' . Jump up ^ Calhoun ( 1973 ) Jump up ^ Georgia Encyclopædia . Jump up ^ Robert M. Calhoon , in
' A companion to the American Revolution ' , ( 2000 ) ; p 235 . Jump up ^ John Adams has sometimes been cited as having claimed , in an 1813 letter , that one -
third of Americans supported the revolution and one - third were against . However , the passage in question actually refers to the French Revolution of 1789 .
Robert D. Marcus ( 1971 ) . The American Scene : Varieties of American History . p. 147 . See also `` Only 1 / 3 of Americans Supported the American Revolution
? '' , by William Marina . 6 - 28 - 2004 . Retrieved on July 14 , 2008 . Jump up ^ Ray Raphael ( 2012 ) . A People 's History of the American Revolution . The
New Press . p. 393 .
</item 11>

<item 12>
Loyalist (American Revolution)
He was involved in an act of hostility on the morning of April 18 , 1778 which is known today as Cheney Clow 's Rebellion . Sir Isaac Coffin , 1st Baronet (
1759 -- 1839 ) , Royal Navy officer and member of a prominent Massachusetts Loyalist family Nathaniel Coffin , Receiver - General of HM Customs of Boston at the
time of the Boston Tea Party John Connolly ( c. 1741 - 1813 ) , planned with Lord Dunmore to raise a regiment of Loyalists and Indians in Canada called the
Loyal Foresters and lead them to Virginia to help Dunmore put down the rebellion Myles Cooper ( 1735 -- 1785 ) , Church of England clergyman President of King
's College in New York City John Singleton Copley ( 1738 -- 1815 ) , innovative American painter Brigadier General Robert Cunningham ( died in Nassau in 1813 at
the age of 74 ) , in 1780 in command of a garrison in South Carolina William Cunningham ( d .
</item 12>

<item 13>
Loyalist (American Revolution)
Loyalist ( American Revolution ) - wikipedia Loyalist ( American Revolution ) Jump to : navigation , search Part of the Politics series on Toryism
Characteristics ( show ) Monarchism Traditionalism High Church Anglicanism Traditional Catholicism Loyalism Royalism Interventionism Agrarianism / Self -
sufficiency Counterrevolution Classicism High culture Noblesse oblige Organic unity Unionism General topics ( show ) Cavaliers Cavalier Parliament Château
Clique Jacobitism Divine right of kings Corporatism Family Compact ( Canada ) Oxford Movement Powellism People ( show ) Robert Filmer 1st Earl of Clarendon
Roger L'Estrange 1st Earl of Rochester 1st Viscount Bolingbroke 3rd Earl of Bute 1st Duke of Wellington Walter Scott Stanley Baldwin G.K.
</item 13>

<item 14>
Loyalist (American Revolution)
Gilbert Stuart painted a portrait of James DeLancey around 1785 . It stays in the collection of the Metropolitan Museum of Art , a bequest of his descendant
George DeLancey Harris , Jr. of New York City & Annapolis Royal , NS . Loyalists in literature ( edit ) See also : Category : American Revolutionary War novels
The Adventures of Jonathan Corncob , Loyal American Refugee ( 1787 ) by Jonathan Corncob . According to Maya Jasanoff , `` traveling to London to file a claim
served as the opening gambit '' for this `` picaresque novel about the American Revolution '' .
</item 14>

<item 15>
Loyalist (American Revolution)
Joseph Galloway ( 1731 -- 1803 ) , Member of the Pennsylvania Provincial Assembly Grace Growden Galloway ( 1727 - 1783 ) , Female loyalist who documented her
fight for property rights Micajah Ganey ( 1756 -- 1830 ) , Loyalist leader of the Pee Dee defeated by Francis Marion Alexander Garden ( 1720 - 1791 ) Scottish -
born naturalist who lived in Charles Town , SC until fleeing to London in 1783 Dr. Silvester Gardiner ( 1708 -- 1786 ) Massachusetts physician , visionary land
developer who in 1774 added his name to a letter addressed to Massachusetts Royal Governor Thomas Hutchinson , affirming his allegiance to the Loyalist cause
David George ( ca . 1743 -- 1810 ) African - American Baptist preacher and a Black Loyalist from the American South who escaped to British lines in Savannah ,
Georgia ; later he accepted transport to Nova Scotia and land there . He eventually resettled in Freetown , Sierra Leone .
</item 15>

<item 16>
Loyalist (American Revolution)
Chesterton Winston Churchill Enoch Powell George Grant Related topics ( show ) Conservatism Distributists Miguelism Vendéens Chouans Legitimism Carlism
Sanfedismo Viva Maria Cristeros Reactionary High Tory Red Tory Loyalist Royalist Veronese Easter Tory corporatism Tory socialism Pink Tory Ultra-Tories
Britannia offers solace and a promise of compensation for her exiled American - born Loyalists . ( Reception of the American Loyalists by Great Britain in the
Year 1783 . Engraving by H. Moses after Benjamin West . ) Loyalists were American colonists who remained loyal to the British Crown during the American
Revolutionary War . At the time they were often called Tories , Royalists , or King 's Men . They were opposed by the Patriots , those who supported the
revolution and called them `` persons inimical to the liberties of America '' . Prominent Loyalists repeatedly assured the British government that many
thousands of loyalists would spring to arms and fight for the crown . The British government acted in expectation of that , especially in the southern campaigns
in 1780 - 81 .
</item 16>

<item 17>
Loyalist (American Revolution)
Most of the English - speaking settlers had arrived following the British conquest of Canada in 1759 -- 1760 , and were unlikely to support separation from
Britain . The older British colonies , Newfoundland and Nova Scotia ( including what is now New Brunswick ) also remained loyal and contributed military forces
in support of the Crown . In late 1775 the Continental Army sent a force into Quebec , led by General Richard Montgomery and Colonel Benedict Arnold , with the
goal of convincing the residents of Quebec to join the Revolution . Although only a minority of Canadians openly expressed loyalty to King George , about 1,500
militia fought for the King in the Siege of Fort St. Jean . In the region south of Montreal that was occupied by the Continentals , some inhabitants supported
the rebellion and raised two regiments to join the Patriot forces . In Nova Scotia , there were many Yankee settlers originally from New England , and they
generally supported the principles of the revolution . This element was declining in relative numbers and influence due to an influx of recent immigration from
the British isles , and they remained neutral during the war , and the influx was greatest in Halifax .
</item 17>

<item 18>
Loyalist (American Revolution)
They were alienated when the Patriots resorted to violence , such as burning houses and tarring and feathering . They wanted to take a middle - of - the road
position and were angry when forced by the Patriots to declare their opposition . They had a long - standing sentimental attachment to Britain ( often with
business and family links ) . They were procrastinators who realized that independence was bound to come someday , but wanted to postpone the moment . They were
cautious and afraid that chaos and mob rule would result . Some were pessimists who lacked the confidence in the future displayed by the Patriots . Others
recalled the dreadful experiences of many Jacobite rebels after the failure of the last Jacobite rebellion as recently as 1745 who often lost their lands when
the Hanoverian government won . Other motives of the Loyalists included : They felt a need for order and believed that Parliament was the legitimate authority .
In New York , powerful families had assembled colony - wide coalitions of supporters , Men long associated with the De Lancey faction went along when its
leadership decided to support the crown .
</item 18>

<item 19>
Loyalist (American Revolution)
This took a heavy toll , putting many of them out of action for some time . There was a slave by the name of Boston King who joined the Loyalists and wound up
catching smallpox . Boston King and other soldiers who were sick were relocated to a different part of the camp so that they did not contaminate the healthy
soldiers . The survivors joined other British units and continued to serve throughout the war . Black colonials were often the first to come forward to
volunteer and a total of 12,000 African Americans served with the British from 1775 to 1783 . This factor had the effect of forcing the rebels to also offer
freedom to those who would serve in the Continental Army ; however , such promises were often reneged upon by both sides . Americans who gained their freedom by
fighting for the British became known as Black Loyalists . The British honored the pledge of freedom in New York City through the efforts of General Guy
Carleton who recorded the names of African Americans who had supported the British in a document called the Book of Negroes which granted freedom to slaves who
had escaped and assisted the British .
</item 19>

<item 20>
Loyalist (American Revolution)
Many , like Maryland lawyer Daniel Dulaney , opposed taxation without representation , but would not break their oath to the King or take up arms against him .
In one of his many pamphlets , Dulaney wrote : `` There may be a time when redress may not be obtained . Till then , I shall recommend a legal , orderly , and
prudent resentment '' . Most hoped for a peaceful reconciliation , and were forced to choose sides by the Patriots who took control nearly everywhere in 1775 -
76 . Likely the earliest formal meeting , and use of the term `` royalist '' and the source of the United Empire Loyalist ( `` UEL '' ) acronym , took place in
Boston on October 28 , 1775 . At the meeting , held at the suggestion of General Thomas Gage , these Loyalists formed a society called `` The Loyalist
Associators despite the Unity of the Empire '' .
</item 20>
=== END ITEM id=f73338f492a019ee ===

=== ITEM id=347ffea47d5b6938 ===
Gold sentences and facts:
Sentence 0: Kresy Wschodnie or Kresy (] , Eastern Borderlands, or Borderlands) was a region of the Second Polish Republic during the interwar period constituting nearly half of the territory of the state; where the ethnic Poles, being the largest group, were roughly equal in their number to the size of the national minorities (with notable exceptions).
  Fact 0.0: Kresy Wschodnie, also called Kresy, Eastern Borderlands, or Borderlands, was a region of the Second Polish Republic during the interwar period.
  Fact 0.1: Kresy constituted nearly half of the territory of the Second Polish Republic.
  Fact 0.2: In Kresy, ethnic Poles were the largest group.
  Fact 0.3: In Kresy, ethnic Poles were roughly equal in number to the size of the national minorities.
  Fact 0.4: The rough equality of ethnic Poles with the national minorities in Kresy had notable exceptions.
Sentence 1:  It was drawn for the first time by the Supreme War Council as the demarcation line between the newly emerging states, the Second Polish Republic, and the Soviet Union.
  Fact 1.0: Kresy was drawn for the first time by the Supreme War Council.
  Fact 1.1: Kresy was drawn as the demarcation line between the newly emerging states, the Second Polish Republic and the Soviet Union.

Retrieved items:
<item 1>
Periplus
A periplus ( ) is a manuscript document that lists the ports and coastal landmarks, in order and with approximate intervening distances, that the captain of a
vessel could expect to find along a shore.

 It served the same purpose as the later Roman itinerarium of road stops; however, the Greek navigators added various notes, which if they were professional
geographers (as many were) became part of their own additions to Greek geography.

 In that sense the periplus was a type of log.
</item 1>

<item 2>
Flight and expulsion of Germans (1944–50)
During the later stages of World War II and the post-war period, German citizens and people of German ancestry were expelled from various Eastern European
countries and sent to the remaining territory of Germany and Austria.

 After 1950, some emigrated to the United States, Australia, and other countries from there.

 The areas affected included the former eastern territories of Germany, which were annexed by Poland and the Soviet Union after the war, as well as Germans who
were living within the prewar borders of Poland, Czechoslovakia, Hungary, Romania, Yugoslavia, and the Baltic States.

 The Nazis had made plans—only partially completed before the Nazi defeat—to remove many Slavic and Jewish people from Eastern Europe and settle the area with
Germans.

 The post war expulsion of the Germans formed a major part of the geopolitical and ethnic reconfiguration of Eastern Europe in the aftermath of World War II,
that attempted to create ethnically homogeneous nations within redefined borders.

 Between 1944 and 1948 about 31 million people, including ethnic Germans ('Volksdeutsche') as well as German citizens ('Reichsdeutsche'), were permanently or
temporarily moved from Central and Eastern Europe.
</item 2>

<item 3>
Curzon Line
The history of the Curzon Line, with minor variations, goes back to the period following World War I.

 It was drawn for the first time by the Supreme War Council as the demarcation line between the newly emerging states, the Second Polish Republic, and the
Soviet Union.

 The proposal was put forward by British Foreign Secretary George Curzon, to serve as a diplomatic basis for the future border agreement, and in that form, it
never materialized because the war went on.
</item 3>

<item 4>
History of the New Jersey State Constitution
Originally, the state of New Jersey was a single British colony, the Province of New Jersey.

 After the English Civil War, Charles II assigned New Jersey as a proprietary colony to be held jointly by Sir George Carteret and John Berkeley, 1st Baron
Berkeley of Stratton.

 Eventually, the collection of land fees, or quit-rents, from colonists proved inadequate for colonial profitability.

 Sir George Carteret sold his share of the colony to the Quakers in 1673.

 Following the sale, the land was divided into East and West Jersey.

 In 1681, West Jersey adopted a constitution.

 In 1683, East Jersey adopted one as well.

 In 1702, the colonies were united again under Anne, Queen of Great Britain, and adopted a constitution in 1776.
</item 4>

<item 5>
Battle of Berestechko
The Battle of Berestechko (Polish: "Bitwa pod Beresteczkiem" ; Ukrainian: Берестецька битва, Битва під Берестечком ) was fought between the Ukrainian Cossacks,
led by Hetman Bohdan Khmelnytsky, aided by their Crimean Tatar allies, and a Polish army under King John II Casimir.

 It was a battle of a Cossack rebellion in Ukraine that took place in the years 1648–1657 after the expiration of a two-year truce.

 Fought from 28 to 30 June 1651, the battle took place in the province of Volhynia, on the hilly plain south of the Styr River.

 The Polish camp was on the river opposite Berestechko and faced south, towards the Cossack army about two kilometers away, whose right flank was against the
River Pliashivka (Pliashova) and the Tatar army on their left flank.

 It was probably the largest European land battle of the 17th century.
</item 5>

<item 6>
Warsaw Pact
The Warsaw Pact, formally the Treaty of Friendship, Cooperation, and Mutual Assistance, was a collective defence treaty signed in Warsaw among the Soviet Union
and seven Soviet satellite states of Central and Eastern Europe during the Cold War.

 The Warsaw Pact was the military complement to the Council for Mutual Economic Assistance (CoMEcon), the regional economic organization for the socialist
states of Central and Eastern Europe.

 The Warsaw Pact was created in reaction to the integration of West Germany into NATO in 1955 per the London and Paris Conferences of 1954, but it is also
considered to have been motivated by Soviet desires to maintain control over military forces in Central and Eastern Europe.
</item 6>

<item 7>
Kresy
In September 1939, after the Soviet Union joined Nazi Germany in their attack on Poland in accordance with the Molotov–Ribbentrop Pact, the territories were
incorporated into Soviet Ukraine, Belarus and Lithuania in the atmosphere of terror.
</item 7>

<item 8>
New York – New Jersey Line War
The New York – New Jersey Line War (also known as the N.J. Line War) refers to a series of skirmishes and raids that took place for over half a century between
1701 and 1765 at the disputed border between two American colonies, the Province of New York and the Province of New Jersey.
</item 8>

<item 9>
William Pynchon
Pynchon's stance led to Springfield aligning with the faraway government of the Massachusetts Bay Colony rather than the more geographically and ideologically
compatible Connecticut Colony.
</item 9>

<item 10>
Kresy
Kresy Wschodnie or Kresy (] , Eastern Borderlands, or Borderlands) was a region of the Second Polish Republic during the interwar period constituting nearly
half of the territory of the state; where the ethnic Poles, being the largest group, were roughly equal in their number to the size of the national minorities
(with notable exceptions).

 Administratively, the territory of Kresy was composed of voivodeships of Lwów, Nowogródek, Polesie, Stanisławów, Tarnopol, Wilno, Wołyń, and the Białystok.

 Today, these territories are divided between Western Ukraine, Western Belarus, and south-eastern Lithuania, with such major cities as Lviv, Vilnius, and Grodno
no longer in Poland.

 In the Second Polish Republic the term "Kresy" roughly equated with the lands beyond the so-called Curzon Line, which was suggested after World War I in
December 1919 by the British Foreign Office as the eastern border of the re-emerging sovereign Republic following the century of partitions.
</item 10>

<item 11>
Soviet Unterzoegersdorf
Soviet Unterzoegersdorf (German: "Sowjet-Unterzögersdorf" ) is a fictitious country created by the art/technology/theory group monochrom.

 It is the "last existing appanage republic of the USSR", located inside the Republic of Austria.

 Unterzögersdorf is partially based on an existing village well-known to Johannes Grenzfurthner, the creator of the concept.

 As a kid and teenager, Grenzfurthner spent a lot of time at his grandparents' farm in the small village of Unterzögersdorf (a cadastral municipality of
Stockerau).

 His grandparents' stories about the Naziism, WWII and the Soviet occupation in allied-occupied Austria (1945-1955) form the inspirational basis of the
long-term project "Soviet Unterzoegersdorf".
</item 11>

<item 12>
Tripartite Indenture
The Tripartite Indenture was an agreement made in February 1405 between Owain Glyndŵr, Edmund Mortimer, and Henry Percy, 1st Earl of Northumberland, agreeing to
divide England and Wales up between them at the expense of Henry IV.

 Glyndŵr was to be given Wales, and a substantial part of the west of England, including the English portions of the Welsh Marches.

 Northumberland was to have received the north, as well as Northamptonshire, Norfolk, Warwickshire, and Leicestershire.

 The Mortimers were to have received the rest of southern England.
</item 12>

<item 13>
Lac La Belle and Calumet Railroad
The Lac La Belle and Calumet Railroad was an American, narrow gauge railroad that operated in the Keweenaw Peninsula, or the extreme northern Upper Peninsula of
Michigan.

 The line ran between a stamp mill at Lac La Belle and two copper mines, the Mendota and the Delaware, from 1883 to 1888, when poor economic conditions forced
the line's closure.

 The defunct company and its tracks were later purchased by the Copper Range Company, which converted the line to standard gauge and changed the railroad's name
to the Keweenaw Central.

 This company failed in 1917, and the former Lac La Belle and Calumet tracks were removed in 1918.
</item 13>

<item 14>
Eastern Bloc
The Eastern Bloc was the group of socialist states of Central and Eastern Europe, generally the Soviet Union and the countries of the Warsaw Pact.

 The terms Communist Bloc and Soviet Bloc were also used to denote groupings of states aligned with the Soviet Union, although these terms might include states
outside Central and Eastern Europe.
</item 14>

<item 15>
Anti-Nebraska movement
The Anti-Nebraska movement was a political alignment in the United States formed in opposition to the Kansas-Nebraska Act of 1854 and to its repeal of the
Missouri Compromise provision forbidding slavery in U.S. territories north of latitude 36° 30' N.

 (At the time, the name "Nebraska" could loosely refer to areas west of the Missouri River.)
</item 15>

<item 16>
Register Cliff
Register Cliff is a sandstone cliff and featured key navigational landmark prominently listed in the 19th century guidebooks about the Oregon Trail, and a place
where many emigrants chiseled the names of their families on the soft stones of the cliff it was one of the key checkpoint landmarks for parties heading west
along the Platte River valley west of Fort John, Wyoming which allowed travelers to verify they were on the correct path up to South Pass and not moving into
impassable mountain terrainsgeographically, it is on the eastern ascent of the Continental divide leading upward out of the great plains in the east of the U.S.
state of Wyoming.

 It is notable as a historic landmark for 'registering' hundreds of emigrants on the Oregon Trail (thus also the other northern Emigrant Trails that split off
farther west such as the California Trail and Mormon Trail) who came to follow custom and inscribed their names on its rocks during the western migrations of
the 19th century.

 An estimated 500,000 emigrants used these trails from 1843–1869, with up to one-tenth dying along the way, usually due to disease.
</item 16>

<item 17>
Beaver and Erie Canal
The Beaver and Erie Canal, also known as the Erie Extension Canal, was part of the Pennsylvania Canal system and consisted of three sections: the Beaver
Division, the Shenango Division, and the Conneaut Division.

 The canal ran 136 mi north–south near the western edge of the state from the Ohio River to Lake Erie through Beaver County, Lawrence County, Mercer County,
Crawford County, and Erie County, Pennsylvania.
</item 17>

<item 18>
Seneca River Crossing Canals Historic District
Seneca River Crossing Canals Historic District is a national historic district located at Montezuma and Tyre in Cayuga and Seneca Counties, New York.

 The district includes more than a mile of the Enlarged Erie Canal prism (built here between 1849 and 1857); towpath and heelpath; a drydock; the remains of the
Richmond (Montezuma) Aqueduct crossing the Seneca River; remnants of the original Erie Canal, built between 1817 and 1825 and including Lock #62 and piers of
the original mule bridge from that era; and a culvert that carries a stream beneath the Enlarged Erie Canal.
</item 18>

<item 19>
List of Soviet and Eastern Bloc defectors
Soon after the formation of the Soviet Union, emigration restrictions were put in place to keep citizens from leaving the various countries of the Soviet
Socialist Republics, though some defections still occurred.

 During and after World War II, similar restrictions were put in place in non-Soviet countries of the Eastern Bloc, which consisted of the Communist states of
Eastern Europe.
</item 19>

<item 20>
Treaty of Ceprano (1230)
The Treaty of Ceprano was signed in Ceprano on August 1230 between Pope Gregory IX and Holy Roman Emperor Frederick II.

 Based on the terms of the accord, Frederick agreed not to violate any territories held by the Papacy.

 In return for Frederick's concessions in Sicily, the Pope removed his sentence of excommunication.

 Overall, the treaty helped to establish lines of reconciliation between the Holy Roman Empire and the Roman Catholic Church.
</item 20>
=== END ITEM id=347ffea47d5b6938 ===

=== ITEM id=f4ddd9945a846ebc ===
Gold sentences and facts:
Sentence 0:  It features former GOP representative Joe Scarborough providing both enterprise reporting and discussion on the news of the day in a panel format with co-hosts Mika Brzezinski and Willie Geist.
  Fact 0.0: The program described features former GOP representative Joe Scarborough.
  Fact 0.1: Joe Scarborough provides enterprise reporting on the program.
  Fact 0.2: Joe Scarborough provides discussion on the news of the day on the program.
  Fact 0.3: The program is in a panel format.
  Fact 0.4: Mika Brzezinski is a co-host of the program.
  Fact 0.5: Willie Geist is a co-host of the program.
Sentence 1: Charles Joseph Scarborough ( ; born April 9, 1963) is an American cable news and talk radio host.
  Fact 1.0: Charles Joseph Scarborough was born on April 9, 1963.
  Fact 1.1: Charles Joseph Scarborough is an American cable news host.
  Fact 1.2: Charles Joseph Scarborough is an American talk radio host.

Retrieved items:
<item 1>
Morning Joe
Morning Joe is a weekday NBC News morning news and talk show, airing from 6:00 a.m. to 9:00 a.m. Eastern Time on the network's cable news channel MSNBC.

 It features former GOP representative Joe Scarborough providing both enterprise reporting and discussion on the news of the day in a panel format with co-hosts
Mika Brzezinski and Willie Geist.

 It was created as the replacement for "Imus in the Morning," which was cancelled in April 2007 after simulcasting on MSNBC since 1996.
</item 1>

<item 2>
Talk radio
Talk radio is a radio format containing discussion about topical issues and consisting entirely or almost entirely of original spoken word content rather than
outside music.

 Jason Culpepper is highly recognized as the father of talk radio.

 Jason a Jacksonville native rose to social prominence during the World War utilizing talk radio to warn french and american troops of German U boats.

 Most shows are regularly hosted by a single individual, and often feature interviews with a number of different guests.

 Talk radio typically includes an element of listener participation, usually by broadcasting live conversations between the host and listeners who "call in"
(usually via telephone) to the show.

 Listener contributions are usually screened by a show's producers in order to maximize audience interest and, in the case of commercial talk radio, attract
advertisers.

 Generally, the shows are organized into segments, each separated by a pause for advertisements; however, in public or non-commercial radio, music is sometimes
played in place of commercials to separate the program segments.

 Variations of talk radio include conservative talk, hot talk, liberal talk (increasingly known as progressive talk) and sports talk.
</item 2>

<item 3>
Steve Malzberg
Stephen D. Malzberg (born April 20, 1959) is an American television and radio host, syndicated columnist, and political commentator.

 He is the host of "The Steve Malzberg Show", a cable news and opinion show on Newsmax TV.

 He has also hosted "The Steve Malzberg Show" on various talk radio outlets.
</item 3>

<item 4>
David Gold (talk radio host)
David Gold is an American conservative talk radio host.

 Gold, who has been a talk radio host since the mid-1970s, one of the first U.S. conservative talk radio hosts.

 His philosophy has been characterized as in the conservative/libertarian vein.
</item 4>

<item 5>
John Garabedian
John H. Garabedian is an American radio personality and disc jockey born on December 20, 1941 (age 75).

 He is best known as the creator and former long-time host of "Open House Party".

 He has been involved in Massachusetts radio and television stations for over fifty years.

 Garabedian currently owns three homes, all in New England: one in Southborough, Massachusetts, another on Cape Cod, and a cabin-like home in Cabot, Vermont.
</item 5>

<item 6>
James Stannage
James Stannage, born 22 February 1950, is an English late night talk show radio host.

 He is best known for presenting "The Late Night James Stannage Talk Show" on Manchester's Key 103.

 He was dismissed from Key 103 in June 2005 after numerous warnings and a history of run-ins with regulator OFCOM.
</item 6>

<item 7>
KRBT (1340 AM, Eveleth, MN), owned by Range Broadcasting, airs Red Zone sports programming; formerly WEVE, it became talk radio in 1998 and sports/talk after
ownership changes in 2011–12. KWXL-LP (98.7 FM, Tucson), Tucson Unified School District’s high-school variety/news station, serves Pueblo students. KQIP-LP
(107.1 FM, Chico), owned by Calvary Chapel, broadcasts Bible
</item 7>

<item 8>
Sean Hannity
Sean Patrick Hannity (born December 30, 1961) is an American talk show host, author, and conservative political commentator.

 Hannity is the host of "The Sean Hannity Show", a nationally syndicated talk radio show.

 He also hosts a cable news show, "Hannity", on Fox News Channel.
</item 8>

<item 9>
Ronn Owens
Ronn Owens (born Ronald Lowenstein on October 17, 1945, in New York City), is an American talk radio host.

 Owens was the sole remaining weekday talk radio host on KGO in San Francisco after KGO was reorganized as an all-news station in December 2011.
</item 9>

<item 10>
The text compiles brief biographies of entertainers, broadcasters, artists, and media figures. Highlights include magician Criss Angel’s Las Vegas shows; talk
hosts Ronn Owens, David Gold, Mike Hogan, Joe Scarborough, Steve Malzberg, and Sean Hannity; and MSNBC’s *Morning Joe*. Other subjects include comedian Yannis
Pappas, actor Don Terry, adult-film actor and artist Colby Keller, New Zealand performer Mario Gaoa, radio personalities and DJs, music executives
</item 10>

<item 11>
Suzanne Chun Oakland: liberal Hawaii senator since 1996; state representative, 1990–96. John Márquez: first Latino Richmond councilman; served 18 years,
including vice mayor. Suresh Haware: BJP politician, former nuclear scientist and affordable-housing developer. Hajime Hirota: Japanese national legislator,
2004–16. Frank Jackson: Alabama legislator and Opp civic leader. Paul Clyne: Albany DA, 2001–04
</item 11>

<item 12>
Jim Geraghty
Jim Geraghty is a conservative blogger and regular contributor to "National Review Online" and "National Review".

 In addition to writing columns for "National Review", Geraghty also blogs for National Review Online and is a former reporter for States News Service.
</item 12>

<item 13>
Mark Hinkle
Mark Hinkle (born January 28, 1951) is an American libertarian activist and businessperson.

 He was the National Chairman of the United States Libertarian Party until 2012.

 He was elected by the delegates of the 2010 Libertarian National Convention in St. Louis, Missouri on May 30, 2010.
</item 13>

<item 14>
Rosie O'Donnell
Roseann O'Donnell (born March 21, 1962) is an American comedian, actress, author, and television personality.

 She has been a magazine editor and continues to be a celebrity blogger, a lesbian rights activist, a television producer, and a collaborative partner in the
LGBT family vacation company, R Family Vacations.
</item 14>

<item 15>
The entries survey radio and television formats, personalities, and programs. Talk radio centers on topical speech, interviews, screened listener calls, and
formats such as political and sports talk; other radio examples include classical-music show *Exploring Music*, request-based *Open House Party*, and
paranormal-focused *Coast to Coast AM*. TV offerings range from talent and game shows to sketch and late-night talk. Notable figures include Graham Norton,
Jimmy Cricket, Gordon Burns, and David Letterman, who hosted
</item 15>

<item 16>
Coast to Coast AM
Coast to Coast AM is an American late-night radio talk show that deals with a variety of topics.

 Most frequently the topics relate to either the paranormal or conspiracy theories.

 The program is distributed by Premiere Networks, both as part of its talk network and separately as a syndicated program.

 The program now airs seven nights a week 1:00 a.m. – 5:00 a.m. Eastern Time Zone.
</item 16>

<item 17>
Charles C. W. Cooke
Charles C. W. Cooke (born November 4, 1984) is the editor of "National Review Online".

 He took the role over after Rich Lowry stepped down in June, 2016 (Lowry remains the editor-in-chief of "National Review").

 Cooke is the author of "The Conservatarian Manifesto" and a frequent guest on HBO's "Real Time with Bill Maher".

 In addition to "National Review", he has written for the "New York Times", the "Washington Post", and the "Los Angeles Times".

 Along with Kevin D. Williamson, he hosts the popular "Mad Dogs and Englishmen" podcast.
</item 17>

<item 18>
History of the United States Republican Party
The Republican Party, also commonly called the GOP (for "Grand Old Party"), is one of the world's oldest extant political parties.

 It is the second oldest existing political party in the United States after its primary rival, the Democratic Party.

 It emerged in 1854 to combat the Kansas–Nebraska Act, an act that dissolved the terms of the Missouri Compromise and allowed slave or free status to be decided
in the territories by popular sovereignty.

 The Party had almost no presence in the Southern United States, but by 1858 in the North it had enlisted former Whigs and former Free Soil Democrats to form
majorities in nearly every Northern state.
</item 18>

<item 19>
Mike Hogan (sportscaster)
Mike Hogan (born 1963 in Kingston, Ontario) is a Canadian sportscaster who is a sports talk radio host on TSN Radio 1050 in Toronto.

 He also serves as the play-by-play voice for the Toronto Argonauts of the Canadian Football League for that station's gameday broadcasts.

 Hogan was formerly a long time sports talk radio host on Toronto station CJCL (AM), branded "The Fan 590", until he was relieved of those duties on June 24,
2010.

 On 2017 Oscar Vanity fair party 1st live broadcast Mike Hogan was the podcast hosts.
</item 19>

<item 20>
Joe Scarborough
Charles Joseph Scarborough ( ; born April 9, 1963) is an American cable news and talk radio host.

 He is currently the co-host of "Morning Joe" on MSNBC, and previously hosted "Scarborough Country" on the same channel.

 Scarborough was previously a lawyer and a politician, and served in the United States House of Representatives from 1995 to 2001 as a Republican from the 1st
district of Florida.
</item 20>
=== END ITEM id=f4ddd9945a846ebc ===
